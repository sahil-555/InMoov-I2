import torch
from inmoov_grasp.grasp.feasibility_net import GraspFeasibilityMLP, GraspFeasibilityNet


def test_mlp_forward_shape():
    out = GraspFeasibilityMLP(in_dim=7)(torch.zeros(5, 7))
    assert out.shape == (5,)


def test_mlp_learns_one_batch():
    torch.manual_seed(0)
    net = GraspFeasibilityMLP(in_dim=7)
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    lossf = torch.nn.BCEWithLogitsLoss()
    x = torch.randn(16, 7)
    y = (x[:, 0] > 0).float()
    l0 = lossf(net(x), y).item()
    for _ in range(80):
        opt.zero_grad(); loss = lossf(net(x), y); loss.backward(); opt.step()
    assert loss.item() < l0 * 0.5


def test_cnn_forward_shape():
    out = GraspFeasibilityNet(in_ch=4)(torch.zeros(2, 4, 96, 96))
    assert out.shape == (2,)
