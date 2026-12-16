"""CPU smoke tests on synthetic frames. Run from the repository root."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import _init_paths
from lib.opts import opts
from lib.model.model import create_model
from lib.dataset.datasets.custom_dataset import CustomDataset
from lib.dataset.generic_dataset import GenericDataset
from lib.utils.image import tip_geometry, get_affine_transform
from tools.mot_format import convert


def launcher_args(script, *args, **overrides):
    # Capture the exact arguments the shell would pass to Python without launching
    # distributed workers or reading an actual checkpoint.
    env = dict(os.environ, DATA_ROOT='/tmp/no-dataset', LOAD_MODEL='unused',
               USE_QATTN='1', SPLIT='test', ANN_NAME='train',
               GLOBAL_BATCH='', NUM_EPOCHS='', FUSE='0')
    env.update(overrides)
    command = 'python() { printf "%s\\0" "$@"; }; source "$@"'
    path = 'scripts/' + script + '.sh'
    return subprocess.check_output(['bash', '-c', command, path, path, *args],
                                   env=env, cwd=ROOT).decode().split('\0')[:-1]


def config(script, dataset, *extra):
    raw = launcher_args(script, dataset, *extra)
    args = raw[raw.index('src/' + ('main' if script == 'train' else 'test') + '.py') + 1:]
    parser = opts()
    return parser.update_res_info_and_set_heads(parser.parse(args))


class TipTests(unittest.TestCase):
    def test_trackeval_mot20_distractor(self):
        # Class 6 is a distractor only under the MOT20 evaluation protocol.
        trackeval = Path(os.environ.get('TRACK_EVAL', ROOT / 'third_party/TrackEval'))
        if not (trackeval / 'trackeval/__init__.py').is_file():
            self.skipTest('Install TrackEval or set TRACK_EVAL to run this test')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dataset, name, expected_fp in [('mot17', 'MOT17-02-FRCNN', 1),
                                                ('mot20', 'MOT20-01', 0)]:
                with self.subTest(dataset=dataset):
                    data = root / dataset
                    seq = data / 'train' / name
                    (seq / 'img1').mkdir(parents=True)
                    (seq / 'gt').mkdir()
                    cv2.imwrite(str(seq / 'img1/000001.jpg'), np.zeros((64, 96, 3), np.uint8))
                    (seq / 'gt/gt.txt').write_text('1,1,10,10,12,24,1,1,1\n1,2,50,10,14,26,1,6,1\n')
                    convert(dataset, data, ['train'])
                    tracks = data / 'tracks'
                    tracks.mkdir()
                    (tracks / (name + '.txt')).write_text(
                        '1,1,10,10,12,24,1,-1,-1,-1\n1,2,50,10,14,26,1,-1,-1,-1\n')
                    env = dict(os.environ, DATASET=dataset, DATA_ROOT=str(data), SPLIT='train',
                               TRACKERS_FOLDER=str(tracks), EVAL_DIR=str(data / 'eval'),
                               TRACK_EVAL=str(trackeval.resolve()))
                    subprocess.run(['bash', 'scripts/eval_hota.sh'], cwd=ROOT, env=env,
                                   check=True, stdout=subprocess.DEVNULL)
                    summary = data / 'eval/trackers/pedestrian_summary.txt'
                    fields, values = summary.read_text().splitlines()
                    scores = dict(zip(fields.split(), values.split()))
                    self.assertEqual(int(scores['CLR_TP']), 1)
                    self.assertEqual(int(scores['CLR_FP']), expected_fp)

    def test_dataset_launchers(self):
        names = {'bee24': 'bee', 'mot17': 'mot17', 'mot20': 'mot20',
                 'dancetrack': 'dance', 'sportsmot': 'sports'}
        for dataset, suffix in names.items():
            split = 'val' if dataset in ('dancetrack', 'sportsmot') else 'halfval'
            for mode in ('train', 'test'):
                with self.subTest(dataset=dataset, mode=mode):
                    env = dict(DATA_ROOT='/tmp/data root', SPLIT=split, FUSE='1')
                    extra = ['--exp_id', 'run 1'] if mode == 'train' else ['--output_dir', 'run 1']
                    direct = launcher_args(f'{mode}_{suffix}', *extra, **env)
                    self.assertEqual(direct, launcher_args(mode, dataset, *extra, **env))
                    self.assertEqual(direct[-2:], extra)
                    if mode == 'test':
                        self.assertIn('--fuse', direct)
                        self.assertIn(f'/tmp/data root/annotations/{split}.json', direct)

    def test_dataset_defaults(self):
        # epochs, batch size, key cap, warmup, IoU, appearance, minimum new score
        expected = dict(bee24=(60,24,200,2,.2,.5,.4), mot17=(70,16,256,3,.3,.6,.4),
                        mot20=(70,16,256,3,.3,.6,.4), sportsmot=(80,20,100,3,.3,.6,.4),
                        dancetrack=(90,16,100,3,.3,.7,.5))
        for name, (epochs,batch,k,warm,iou,app,new) in expected.items():
            train, test = [config(mode, name) for mode in ('train','test')]
            self.assertTrue(train.use_qattn and test.use_qattn)
            self.assertEqual((train.num_epochs,train.batch_size,train.K,train.warmup_epochs),
                             (epochs,batch,k,warm))
            self.assertEqual((train.shift,train.scale,train.weight_decay),(.1,.4,.0001))
            self.assertEqual(train.arch, 'dla60' if name == 'sportsmot' else 'dla34')
            self.assertEqual((test.K,test.arch,test.new_thresh),(k,train.arch,new))
            self.assertAlmostEqual(1-test.motion_cost_limit, iou)
            self.assertAlmostEqual(1-test.app_cost_limit, app)
            self.assertEqual(train.reid_weight, .5 if name == 'dancetrack' else 1.)
            self.assertEqual(train.siou_weight,.1)

    def test_tip_alignment(self):
        # Non-multiples of 32 must preserve the stride-four head grid.
        opt = config('test', 'mot17', '--no_pretrained')
        self.assertTrue(opt.hungarian)
        self.assertFalse(config('test', 'mot17', '--greedy').hungarian)
        model = create_model(opt.arch, opt.heads, opt.head_conv, opt).eval()
        x = torch.zeros(1, 3, 72, 100)
        with torch.no_grad():
            for maps in (model(x)[0], model(x, x, x[:, :1])[0]):
                self.assertEqual(maps['hm'].shape[-2:], (18, 25))

    def test_disjoint_siou(self):
        from lib.model.losses import SIoU
        pred = torch.tensor([[0., 0., 4., 4.]], requires_grad=True)
        target = torch.tensor([[7., 1., 11., 5.]])
        loss = SIoU()(pred, target)
        self.assertGreater(loss.item(), 1.)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0)

    def test_translated_box_and_track_lifetime(self):
        from lib.tracker_zoo.dctrack import Tracker
        opt = config('test', 'mot17', '--max_age', '2')
        tracker = Tracker(opt)

        def detection(x, center, offset):
            return dict(bbox=np.array([x, 0., x+10., 10.]), ct=np.array([center, 5.]),
                        tracking=np.array([offset, 0.]), reid=np.array([1., 0.]),
                        score=.95, **{'class': 1})

        tracker.step([])
        first = tracker.step([detection(0., 1., 0.)])[0].track_id
        # Corners coincide after translation, but re-centering would lose the match.
        second = tracker.step([detection(4., 13., -4.)])[0]
        self.assertEqual(second.track_id, first)
        tracker.step([])
        recovered = tracker.step([detection(4., 13., 0.)])[0]
        self.assertEqual(recovered.track_id, first)
        tracker.step([])
        tracker.step([])
        self.assertNotEqual(tracker.step([detection(4., 13., 0.)])[0].track_id, first)

    def test_stacked_heads(self):
        for mode in ('--use_qattn', 'conv'):
            opt = config('train','mot17','--no_pretrained','--num_head_conv','3')
            opt.use_qattn = mode != 'conv'
            model = create_model(opt.arch,opt.heads,opt.head_conv,opt).eval()
            self.assertEqual(len(model.reg),7)
            self.assertEqual(len(model.reid),10)
            self.assertEqual(model.reid[6].kernel_size,(3,3))
            x = torch.randn(1,3,64,96)
            with torch.no_grad():
                self.assertEqual(model(x,x,x[:,:1])[0]['reid'].shape,(1,128,16,24))

    def test_letterbox(self):
        for w,h in [(1920,1080),(450,900),(1500,500)]:
            c,s = tip_geometry(w,h,1088,608)
            m = get_affine_transform(c,s,0,[1088,608])
            self.assertTrue(np.allclose(m[:,2],0,atol=1e-4))
            self.assertAlmostEqual(m[0,0],m[1,1],places=5)
            self.assertAlmostEqual(max(w*m[0,0]/1088,h*m[1,1]/608),1.,places=5)

    def test_prediction_maps(self):
        for name in ('mot17','sportsmot'):
            opt = config('train',name,'--no_pretrained','--device','cpu')
            model = create_model(opt.arch,opt.heads,opt.head_conv,opt).eval()
            self.assertEqual(len(model.reid), 6)
            x = torch.randn(1,3,64,96)
            with torch.no_grad():
                maps = model(x,x,x[:,:1])[0]
            for head, width in opt.heads.items():
                self.assertEqual(tuple(maps[head].shape),(1,width,16,24))

    def test_motion_targets_at_image_edges(self):
        opt = config('train', 'mot17', '--input_w', '1088', '--input_h', '608')
        opt.hm_disturb = opt.lost_disturb = opt.fp_disturb = 0.
        dataset = GenericDataset(opt, 'train')
        dataset.cat_ids, dataset.max_objs = {1: 1}, 1
        self.addCleanup(np.random.set_state, np.random.get_state())
        identity = np.eye(2, 3, dtype=np.float32)
        output = identity / opt.down_ratio
        for x, y in [(100, 100), (1060, 100), (100, 580), (1060, 580)]:
            with self.subTest(x=x, y=y):
                ann = dict(category_id=1, track_id=1, bbox=[x, y, 28, 28])
                _, centers, ids = dataset._get_pre_dets([ann], identity, output)
                box, amodal = dataset._get_bbox_output(ann['bbox'], output)
                targets = {}
                dataset._init_ret(targets)
                dataset._add_instance(targets, 0, 1, box, amodal, ann, centers, ids)
                self.assertTrue(targets['tracking_mask'][0].all())
                # Both offsets start at the integer cell for a stationary object.
                np.testing.assert_allclose(targets['tracking'][0], targets['reg'][0])

        # A box can still cover input pixels after collapsing on the output grid.
        tiny = dict(category_id=1, track_id=2, bbox=[1084, 604, 4, 4])
        hm, centers, ids = dataset._get_pre_dets([tiny], identity, output)
        self.assertEqual((centers, ids), ([], []))
        self.assertEqual(hm.max(), 1.)

    def test_two_frames(self):
        from lib.trainer import GenericLoss
        with TemporaryDirectory() as root:
            seq = Path(root)/'train'/'dancetrack0001'
            (seq/'img1').mkdir(parents=True)
            (seq/'gt').mkdir()
            rows=[]
            for i in (1,2):
                cv2.imwrite(str(seq/'img1'/('%08d.jpg'%i)),np.full((64,96,3),100,np.uint8))
                for j in (1,2,3):
                    rows.append(f'{i},{j},{16*j+i},20,12,25,1,1,1')
            (seq/'gt'/'gt.txt').write_text('\n'.join(rows))
            convert('dancetrack',root,['train'])
            opt=config('train','dancetrack','--device','cpu','--no_pretrained',
                       '--input_h','64','--input_w','96','--K','1','--custom_dataset_img_path',
                       str(Path(root)/'train'),'--custom_dataset_ann_path',
                       str(Path(root)/'annotations/train.json'))
            opt.device=torch.device('cpu')
            dataset=CustomDataset(opt,'train')
            self.assertEqual(dataset.max_objs, 3)  # All three labels survive K=1.
            identity = np.eye(2, 3, dtype=np.float32)
            opt.lost_disturb, opt.fp_disturb = 1., 1.
            annotations = [dict(category_id=1, track_id=1, bbox=[16, 20, 12, 24])]
            hm, centers, ids = dataset._get_pre_dets(annotations, identity, identity / opt.down_ratio)
            self.assertEqual(ids, [1])
            self.assertTrue(np.allclose(centers[0], [5.5, 8.]))
            self.assertGreater(hm.max(), 0.)
            opt.lost_disturb, opt.fp_disturb = .4, .1
            batch=next(iter(torch.utils.data.DataLoader(dataset,batch_size=2)))
            self.assertEqual(batch['pre_hm'][0].count_nonzero().item(),0)
            self.assertEqual(batch['tracking_mask'][0].sum().item(),0)
            self.assertGreater(batch['tracking_mask'][1].sum().item(),0)
            model=create_model(opt.arch,opt.heads,opt.head_conv,opt).train()
            outputs=model(batch['image'],batch['pre_img'],batch['pre_hm'])
            loss,_=GenericLoss(opt)(outputs,batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for grad in (model.reid[2].weight.grad, model.hm[0].conv3.weight.grad):
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum()>0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(12)
    np.random.seed(12)
    unittest.main()
