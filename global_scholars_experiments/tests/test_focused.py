import torch

from global_scholars_experiments.focused_run import resume_state, save_resume


def test_optimizer_checkpoint_restores_training_position(tmp_path):
    model = torch.nn.Linear(3, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    loss = model(torch.ones(2, 3)).sum()
    loss.backward(); optimizer.step(); optimizer.zero_grad()
    expected = {name: value.detach().clone() for name, value in model.state_dict().items()}
    path = tmp_path / "resume.pt"
    save_resume(path, model, optimizer, scaler, epoch=2, next_batch=19, step=57, best_score=.42)
    with torch.no_grad():
        for parameter in model.parameters(): parameter.zero_()
    position = resume_state(path, model, optimizer, scaler)
    assert position == (2, 19, 57, .42)
    for name, value in model.state_dict().items():
        assert torch.equal(value, expected[name])
