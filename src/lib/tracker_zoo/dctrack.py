from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import numpy as np
from lib.utils.basetrack import BaseTrack, TrackState
from collections import deque
from lib.utils.match import  embedding_distance, linear_assignment, iou_distance, ct_distance_iou_match
class STrack(BaseTrack):
  # Overwritten from the tracker options. These defaults match the reported association.
  reid_momentum = 0.4
  def __init__(self, tlbr, cls_id, ct, tracking_offset, score, feat):
    # wait activate
    self.tlbr = tlbr
    self.cls_id = cls_id
    self.ct = ct
    self.tracking_offset = tracking_offset
    self.score = score

    self.is_activated = False
    self.tracklet_len = 0

    self.smooth_feat = None
    self.curr_feat = None
    self.features = deque([], maxlen=30)
    self.gamma = self.reid_momentum
    if feat is not None:
        self.update_features(feat, score)

  def update_features(self, feat, score = None):
    # Confidence-adaptive template update, followed by L2 renormalization.
    # smooth = gamma * smooth * (1 - score) + (1 - gamma) * feat * score
    feat = np.asarray(feat, dtype=np.float32).copy()
    feat /= max(np.linalg.norm(feat), 1e-12)
    self.curr_feat = feat
    if self.smooth_feat is None:
      self.smooth_feat = feat
    else:
      gamma = self.reid_momentum
      self.smooth_feat = gamma * self.smooth_feat * (1 - score) + (1 - gamma) * feat * score
    self.features.append(feat)
    self.smooth_feat /= max(np.linalg.norm(self.smooth_feat), 1e-12)


  def activate(self, frame_id):
    """Start a new tracklet"""
    self.track_id = self.next_id()
    self.tracklet_len = 0
    self.state = TrackState.Tracked
    self.is_activated = True

    self.frame_id = frame_id
    self.start_frame = frame_id

  def re_activate(self, new_track, frame_id, new_id=False):
    self.tlbr = new_track.tlbr
    self.ct = new_track.ct
    self.tracking_offset = new_track.tracking_offset
    self.cls_id = new_track.cls_id
    self.score = new_track.score
    if new_track.curr_feat is not None:
      self.update_features(new_track.curr_feat, new_track.score)

    self.tracklet_len = 0
    self.state = TrackState.Tracked
    self.is_activated = True
    self.frame_id = frame_id
    if new_id:
      self.track_id = self.next_id()

  def update(self, new_track, frame_id):
    """
    Update a matched track :type new_track:
    """
    self.frame_id = frame_id
    self.tracklet_len += 1

    self.tlbr = new_track.tlbr
    self.ct = new_track.ct
    self.tracking_offset = new_track.tracking_offset
    self.cls_id = new_track.cls_id
    if new_track.curr_feat is not None:
      self.update_features(new_track.curr_feat, new_track.score)

    self.state = TrackState.Tracked
    self.is_activated = True

    self.score = new_track.score

  def __repr__(self):
    return 'OT_{}_({}-{})'.format(self.track_id, self.start_frame, self.end_frame)


class Tracker(object):
  def __init__(self, opt):
    self.opt = opt
    self.max_time_lost = opt.max_age
    self.motion_cost_limit = opt.motion_cost_limit
    self.app_cost_limit = opt.app_cost_limit
    self.app_iou_gate = opt.app_iou_gate
    STrack.reid_momentum = opt.reid_momentum
    self.reset()

  def reset(self):# reset tracker for every seq
    self.frame_id = 0
    self.tracks = [] # total tracklets pre_frame
    self.tracked_stracks = []  # type: list[STrack]
    self.lost_stracks = []  # type: list[STrack]
    self.removed_stracks = []  # type: list[STrack]
    self.num_emb = 0

  def step(self, results):
    self.frame_id += 1
    activated_starcks = []
    refind_stracks = []
    lost_stracks = []
    removed_stracks = []

    # Expire stale templates before they can compete for a detection.
    expired = [t for t in self.lost_stracks if self.frame_id - t.end_frame > self.max_time_lost]
    for track in expired:
      track.mark_removed()
    removed_stracks.extend(expired)
    self.lost_stracks = sub_stracks(self.lost_stracks, expired)

    if len(results):
      dets = [STrack(x['bbox'], x['class'], x['ct'], x['tracking'], x['score'], x['reid'])
                        for x in results]
    else:
      dets = []

    tracked_stracks = self.tracked_stracks

    # First match active tracks by motion-compensated overlap.
    matches, u_track, u_det = ct_distance_iou_match(
        tracked_stracks, dets, self.motion_cost_limit, is_hungarian=self.opt.hungarian)
    for itracked, idet in matches:
      track = tracked_stracks[itracked]
      det =  dets[idet]
      if track.state == TrackState.Tracked:
        track.update(det, self.frame_id)
        activated_starcks.append(track)

    for it in u_track:#  add to lost_stracks
      track = tracked_stracks[it]
      track.mark_lost()
      lost_stracks.append(track)

    """ Step 2: Associating lost tracks """
    dets = [dets[i] for i in u_det]
    dist = embedding_distance(self.lost_stracks, dets)
    if len(self.lost_stracks) > 0 and len(dets) > 0:
      iou_dist = iou_distance(self.lost_stracks, dets)
      dist[iou_dist > self.app_iou_gate] = 1.0
    matches, u_track, u_det = linear_assignment(dist, thresh=self.app_cost_limit)
    self.num_emb += len(matches)
    for itracked, idet in matches:
      track =self.lost_stracks[itracked]
      det =  dets[idet]
      if track.state == TrackState.Lost:
        track.re_activate(det, self.frame_id, new_id=False)# act_tracked - act_tracked  add to  activated_starcks.
        refind_stracks.append(track)


    # Initialize remaining high-confidence detections.
    for inew in u_det:
      track = dets[inew]
      if track.score < self.opt.new_thresh:
        continue
      track.activate(self.frame_id)
      activated_starcks.append(track)


    """ Summary... """
    self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
    self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
    self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
    self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
    self.lost_stracks.extend(lost_stracks)
    self.lost_stracks = sub_stracks(self.lost_stracks, removed_stracks)
    self.removed_stracks.extend(removed_stracks)
    # self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)
    output_stracks = [track for track in self.tracked_stracks if track.is_activated]
    self.tracks = output_stracks

    return output_stracks


def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.track_id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res

def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[t.track_id] = t
    for t in tlistb:
        tid = t.track_id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())

def remove_duplicate_stracks(stracksa, stracksb):
    pdist = iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if not i in dupa]
    resb = [t for i, t in enumerate(stracksb) if not i in dupb]
    return resa, resb
