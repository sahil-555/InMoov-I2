import torch

from inmoov_grasp.grasp.synth_net import GraspSynthNet, PointNetEncoder


def test_encoder_permutation_invariant():
    net = PointNetEncoder(feat_dim=64).eval()
    pts = torch.randn(2, 128, 3)
    perm = pts[:, torch.randperm(128), :]
    with torch.no_grad():
        a = net(pts)
        b = net(perm)
    assert a.shape == (2, 64)
    assert torch.allclose(a, b, atol=1e-5)   # max-pool is order-invariant


def test_forward_and_split_shapes():
    out = GraspSynthNet().eval()(torch.randn(4, 256, 3))
    assert out.shape == (4, 3)
    feas, clos, wrist = GraspSynthNet.split(out)
    assert feas.shape == (4,) and clos.shape == (4,) and wrist.shape == (4,)
    assert torch.all((feas >= 0) & (feas <= 1))


def test_learns_one_batch():
    torch.manual_seed(0)
    net = GraspSynthNet()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    bce = torch.nn.BCEWithLogitsLoss()
    pts = torch.randn(16, 64, 3)
    # separable target: feasibility from cloud spread
    y = (pts.std(dim=1).mean(dim=1) > pts.std(dim=1).mean(dim=1).median()).float()
    l0 = bce(net(pts)[:, 0], y).item()
    for _ in range(60):
        opt.zero_grad(); loss = bce(net(pts)[:, 0], y); loss.backward(); opt.step()
    assert loss.item() < l0
