import unittest

import torch
import torch.nn.functional as F

from models.ReScout.reroi import (RevisableROI, coverage_map, from_tiles,
                                reroi_loss, select_tiles, to_tiles)


class ReROITests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_tile_roundtrip_noncontiguous(self):
        x = torch.randn(2, 3, 16, 24, 32).transpose(-1, -2)
        self.assertTrue(torch.equal(x, from_tiles(to_tiles(x, 8), x.shape[-3:])))

    def test_rescue_reactivates_outside_initial(self):
        coarse = torch.zeros(1, 1, 16, 16, 16)
        coarse[:, :, :8, :8, :8] = 10
        initial = select_tiles(coarse, 8, 1)
        risk = torch.zeros_like(coarse)
        risk[:, :, 8:, 8:, 8:] = 20
        rescue = select_tiles(risk, 8, 1, initial)
        self.assertEqual(initial.item(), 0)
        self.assertEqual(rescue.item(), 7)
        lesion = torch.zeros_like(coarse)
        lesion[:, :, 12:14, 12:14, 12:14] = 1
        before = coverage_map(initial, (16, 16, 16), 8, torch.float32)
        after = coverage_map(torch.cat((initial, rescue), 1), (16, 16, 16), 8, torch.float32)
        self.assertEqual((before * lesion).sum().item(), 0)
        self.assertEqual((after * lesion).sum().item(), lesion.sum().item())

    def make_case(self, rescue=2, routing="scout"):
        module = RevisableROI(8, 4, size=8, initial=2, rescue=rescue, width=8, routing=routing)
        image = torch.randn(2, 4, 16, 16, 16)
        coarse = torch.randn(2, 4, 16, 16, 16, requires_grad=True)
        feature = torch.randn(2, 8, 8, 8, 8, requires_grad=True)
        mask = torch.tensor([[True, False, False, True], [False, True, False, False]])
        image = image * mask[:, :, None, None, None]
        target = F.one_hot(torch.randint(0, 4, (2, 16, 16, 16)), 4).permute(0, 4, 1, 2, 3).float()
        return module, image, coarse, feature, mask, target

    def test_forward_backward_and_unprocessed_regions_unchanged(self):
        module, image, coarse, feature, mask, target = self.make_case()
        logits, details = module(image, coarse, feature, mask)
        loss, metrics = reroi_loss(details, target)
        loss = loss + F.cross_entropy(logits, target.argmax(1))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, p in module.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(module.scout[-1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(module.refiner.body[0].weight.grad.abs().sum().item(), 0)
        outside = (1 - details["final_coverage"]).expand_as(logits).bool()
        self.assertTrue(torch.equal(logits[outside], coarse[outside]))
        self.assertGreaterEqual(metrics["roi_coverage_after"], metrics["roi_coverage_before"])
        self.assertEqual(metrics["roi_processed_fraction"].item(), 0.5)
        for a, b in zip(details["initial_indices"], details["rescue_indices"]):
            self.assertEqual(len(set(a.tolist()) & set(b.tolist())), 0)

    def test_background_and_full_coverage_loss_finite(self):
        module, image, coarse, feature, mask, target = self.make_case()
        target.zero_(); target[:, 0] = 1
        _, details = module(image, coarse, feature, mask)
        loss, metrics = reroi_loss(details, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(metrics["roi_nonempty_crops"].item(), 0)
        details["initial_coverage"] = torch.ones_like(details["initial_coverage"])
        loss, metrics = reroi_loss(details, target)
        self.assertEqual(metrics["roi_scout_bce"].item(), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_one_voxel_lesion_is_retained_by_scout_target(self):
        module, image, coarse, feature, mask, target = self.make_case()
        _, details = module(image, coarse, feature, mask)
        target.zero_(); target[:, 0] = 1
        target[0, 0, 1, 1, 1] = 0; target[0, 1, 1, 1, 1] = 1
        details["initial_coverage"].zero_()
        loss, _ = reroi_loss(details, target)
        loss.backward()
        self.assertGreater(module.scout[-1].weight.grad.abs().sum().item(), 0)

    def test_no_rescue_and_equal_budget_ablation_modes(self):
        for mode in ("scout", "coarse", "random"):
            module, image, coarse, feature, mask, target = self.make_case(rescue=0, routing=mode)
            _, details = module(image, coarse, feature, mask)
            self.assertEqual(details["rescue_indices"].shape, (2, 0))
            self.assertTrue(torch.equal(details["initial_coverage"], details["final_coverage"]))
        module, image, coarse, feature, mask, _ = self.make_case(rescue=99)
        _, details = module(image, coarse, feature, mask)
        self.assertTrue(torch.all(details["final_coverage"] == 1))

    def test_serialization_and_label_independent_routing(self):
        module, image, coarse, feature, mask, target = self.make_case()
        clone, *_ = self.make_case()
        clone.load_state_dict(module.state_dict())
        module.eval(); clone.eval()
        with torch.no_grad():
            a, da = module(image, coarse, feature, mask)
            # Different loss labels cannot affect either inference selection or output.
            reroi_loss(da, target.roll(1, 1))
            b, db = clone(image, coarse, feature, mask)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(da["rescue_indices"], db["rescue_indices"]))

    def test_invalid_grid_rejected(self):
        with self.assertRaises(ValueError):
            to_tiles(torch.randn(1, 2, 17, 16, 16), 8)


if __name__ == "__main__":
    unittest.main()
