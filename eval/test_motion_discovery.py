"""Independent source-only and correspondence controls for multi-motion discovery."""
import unittest

import cv2
import numpy as np

from cadence.motion_discovery import discover_correspondence_motions, discover_pair_motions


def transformed(points, matrix):
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def similarity(center, angle, scale, offset):
    cosine, sine = np.cos(angle)*scale, np.sin(angle)*scale
    matrix = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]], np.float64)
    matrix[:2,2] = np.asarray(center) + offset - matrix[:2,:2] @ center
    return matrix


def geometric_fixture(noise=.08, outliers=0):
    rng = np.random.default_rng(819)
    groups = [rng.uniform((40,40),(220,180),(130,2)),
              rng.uniform((340,40),(540,190),(110,2)),
              rng.uniform((130,290),(470,450),(160,2))]
    matrices = [similarity((130,110), 0, 1, (18,-9)),
                similarity((440,110), .04, 1.06, (-20,15)), np.eye(3)]
    source = np.concatenate(groups)
    target = np.concatenate([transformed(group, matrix) for group,matrix in zip(groups,matrices)])
    target += rng.normal(0, noise, target.shape)
    if outliers:
        source = np.concatenate((source,rng.uniform((20,20),(620,480),(outliers,2))))
        target = np.concatenate((target,rng.uniform((20,20),(620,480),(outliers,2))))
    return source, target, groups, matrices


def image_fixture(noise=0, redraw=False):
    """Create independent layers, then expose only the two flattened observations."""
    rng = np.random.default_rng(451)
    shape = (480,640)
    def texture():
        gray = cv2.GaussianBlur(rng.uniform(15,235,shape).astype(np.float32),(5,5),.65)
        for _ in range(150):
            point = (int(rng.integers(10,630)), int(rng.integers(10,470)))
            cv2.circle(gray, point, int(rng.integers(2,7)), float(rng.integers(15,235)), -1)
        return np.repeat(gray[...,None],3,axis=2)
    background = texture()
    camera = similarity((0,0),0,1,(-6,3))
    first = background.copy()
    second = cv2.warpAffine(background,camera[:2],shape[::-1],flags=cv2.INTER_CUBIC)
    truth = [camera]
    definitions = [((50,200,40,200), similarity((120,125),0,1,(22,-7))),
                   ((240,430,330,560), similarity((445,335),.06,1.04,(-20,-10))),
                   ((270,430,60,225), np.eye(3))]
    for bounds, matrix in definitions:
        mask = np.zeros(shape,np.uint8)
        y0,y1,x0,x1 = bounds
        mask[y0:y1,x0:x1] = 1
        drawing = texture()
        first[mask>0] = drawing[mask>0]
        next_drawing = texture() if redraw else drawing
        moved = cv2.warpAffine(next_drawing,matrix[:2],shape[::-1],flags=cv2.INTER_CUBIC)
        moved_mask = cv2.warpAffine(mask,matrix[:2],shape[::-1],flags=cv2.INTER_NEAREST)>0
        second[moved_mask] = moved[moved_mask]
        truth.append(matrix)
    first = np.clip(first+rng.normal(0,noise,first.shape),0,255).astype(np.float32)
    second = np.clip(second+rng.normal(0,noise,second.shape),0,255).astype(np.float32)
    return first,second,truth


class MotionDiscoveryTests(unittest.TestCase):
    def test_independent_translation_similarity_and_identity(self):
        source,target,groups,truth = geometric_fixture(outliers=70)
        result = discover_correspondence_motions(source,target,(512,640))
        supported = [hypothesis for hypothesis in result.hypotheses if hypothesis.validated]
        self.assertEqual(len(supported),3)
        for points,matrix in zip(groups,truth):
            best = min(supported,key=lambda h:np.linalg.norm(transformed(points,h.matrix)-transformed(points,matrix),axis=1).mean())
            self.assertLess(np.linalg.norm(transformed(points,best.matrix)-transformed(points,matrix),axis=1).mean(),.1)
        self.assertEqual({hypothesis.model for hypothesis in supported},{'translation','similarity','identity'})
        self.assertGreaterEqual(len(result.unassigned_indices),65)

    def test_identity_is_supported_not_fallback(self):
        rng = np.random.default_rng(92)
        points = rng.uniform((30,30),(610,450),(160,2))
        result = discover_correspondence_motions(points,points,(480,640))
        supported = [hypothesis for hypothesis in result.hypotheses if hypothesis.validated]
        self.assertEqual(len(supported),1)
        self.assertEqual(supported[0].model,'identity')
        self.assertTrue(np.array_equal(supported[0].matrix,np.eye(3)))

    def test_redraw_correspondences_do_not_create_supported_motion(self):
        rng = np.random.default_rng(829)
        source = rng.uniform((20,20),(620,460),(250,2))
        target = rng.uniform((20,20),(620,460),(250,2))
        result = discover_correspondence_motions(source,target,(480,640))
        self.assertFalse(any(hypothesis.validated for hypothesis in result.hypotheses))
        self.assertEqual(len(result.unassigned_indices),250)

    def test_noise_does_not_merge_separate_geometries(self):
        source,target,groups,truth = geometric_fixture(noise=.45,outliers=80)
        result = discover_correspondence_motions(source,target,(512,640))
        supported = [hypothesis for hypothesis in result.hypotheses if hypothesis.validated]
        for points,matrix in zip(groups,truth):
            error = min(np.linalg.norm(transformed(points,hypothesis.matrix)-transformed(points,matrix),axis=1).mean()
                        for hypothesis in supported)
            self.assertLess(error,.3)

    def test_test_targets_cannot_change_fitted_transform(self):
        rng = np.random.default_rng(19)
        source = rng.uniform((30,30),(610,450),(200,2))
        target = source + [12,-8] + rng.normal(0,.1,source.shape)
        original = discover_correspondence_motions(source,target,(480,640),max_motions=1)
        changed = target.copy()
        changed[original.diagnostics['test_indices']] += [40,0]
        # Keep changed observations inside the frame without touching training values.
        changed[:,0] = np.minimum(changed[:,0],639)
        after = discover_correspondence_motions(source,changed,(480,640),max_motions=1)
        self.assertTrue(np.array_equal(original.hypotheses[0].matrix,after.hypotheses[0].matrix))
        self.assertTrue(original.hypotheses[0].validated)
        self.assertFalse(after.hypotheses[0].validated)

    def test_unobserved_support_remains_unassigned(self):
        points = np.array([[30,30],[40,50],[50,40]],np.float64)
        result = discover_correspondence_motions(points,points,(128,128))
        self.assertFalse(result.hypotheses)
        self.assertEqual(result.status,'insufficient_correspondences')
        self.assertTrue(np.array_equal(result.unassigned_indices,np.arange(3)))

    def test_minority_motion_survives_overlapping_spatial_footprints(self):
        rng = np.random.default_rng(444)
        source = rng.uniform((30,30),(610,450),(400,2))
        target = source.copy()
        target[:105] += [-9,3]
        target += rng.normal(0,.15,target.shape)
        result = discover_correspondence_motions(source,target,(480,640))
        supported = [h for h in result.hypotheses if h.validated]
        self.assertEqual(len(supported),2)
        self.assertTrue(any(np.linalg.norm(h.matrix[:2,2]-[-9,3]) < .15 for h in supported))

    def test_translation_cohorts_do_not_merge_into_blended_similarity(self):
        rng = np.random.default_rng(245)
        groups = [rng.uniform((40,100),(200,210),(150,2)),
                  rng.uniform((340,100),(500,210),(150,2))]
        source = np.concatenate(groups)
        target = np.concatenate((groups[0]+[-1.2,0],groups[1]+[-4.2,0]))
        target += rng.normal(0,.15,target.shape)
        result = discover_correspondence_motions(source,target,(480,640))
        supported = [h for h in result.hypotheses if h.validated]
        self.assertEqual(len(supported),2)
        for group,offset in zip(groups,([-1.2,0],[-4.2,0])):
            best = min(np.linalg.norm(transformed(group,h.matrix)-group-offset,axis=1).mean() for h in supported)
            self.assertLess(best,.2)

    def test_noisy_aliases_cannot_reclaim_dominant_model_support(self):
        rng = np.random.default_rng(707)
        source = rng.uniform((30,30),(610,450),(800,2))
        target = source+[-7,2]+rng.normal(0,.6,source.shape)
        result = discover_correspondence_motions(source,target,(480,640))
        supported = [h for h in result.hypotheses if h.validated]
        self.assertEqual(len(supported),1)
        self.assertLess(np.linalg.norm(supported[0].matrix[:2,2]-[-7,2]),.15)

    def test_single_training_block_cannot_claim_spatial_validation(self):
        points = np.random.default_rng(51).uniform((66,66),(92,92),(70,2))
        result = discover_correspondence_motions(points,points,(128,128))
        self.assertFalse(any(h.validated for h in result.hypotheses))

    def test_whole_frame_images_recover_independent_motions_without_metadata(self):
        first,second,truth = image_fixture(noise=1)
        result = discover_pair_motions(first,second,max_features=5000)
        supported = [hypothesis for hypothesis in result.hypotheses if hypothesis.validated]
        probes = np.array([[100,100],[150,150],[400,300],[500,400]],np.float64)
        for matrix in truth:
            error = min(np.linalg.norm(transformed(probes,h.matrix)-transformed(probes,matrix),axis=1).mean()
                        for h in supported)
            self.assertLess(error,.75)
        self.assertEqual(len(supported),4)

    def test_redrawn_image_patches_do_not_override_retained_background(self):
        first,second,truth = image_fixture(noise=1,redraw=True)
        result = discover_pair_motions(first,second,max_features=5000)
        supported = [hypothesis for hypothesis in result.hypotheses if hypothesis.validated]
        self.assertEqual(len(supported),1)
        self.assertTrue(np.allclose(supported[0].matrix,truth[0],atol=.15))

    def test_blank_images_do_not_return_identity(self):
        first = np.full((128,128,3),80,np.float32)
        result = discover_pair_motions(first,first)
        self.assertFalse(result.hypotheses)
        self.assertEqual(len(result.source_points),0)

    def test_invalid_inputs_fail_explicitly(self):
        with self.assertRaises(ValueError):
            discover_pair_motions(np.zeros((64,64,3)),np.zeros((65,64,3)))
        with self.assertRaises(ValueError):
            discover_correspondence_motions(np.array([[np.nan,1]]),np.array([[1,1]]),(64,64))
        with self.assertRaises(ValueError):
            discover_pair_motions(np.zeros((64,64,3)),np.zeros((64,64,3)),descriptor_ratio=1)
        for option in ({'max_features':47},{'max_features':50.5},{'ransac_threshold':0},
                       {'min_inliers':7},{'max_motions':0},{'validation_block_size':3},{'seed':-1}):
            with self.subTest(option=option), self.assertRaises(ValueError):
                discover_pair_motions(np.zeros((64,64,3)),np.zeros((64,64,3)),**option)
        for source,target in (([[64,0]],[[0,0]]),([[1,1]],[[-1,0]])):
            with self.assertRaises(ValueError):
                discover_correspondence_motions(source,target,(64,64))
        with self.assertRaises(ValueError):
            discover_correspondence_motions([[1,1]],[[2,2]],(64,64),match_distances=[-1])


if __name__ == '__main__':
    unittest.main()
