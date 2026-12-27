import torch


def symmetrical_logit_kl(
    adam_logits: torch.Tensor,
    eve_logits: torch.Tensor,
    reduction: str = "batchmean",
):
    a = torch.nn.functional.kl_div(
        torch.log_softmax(adam_logits, dim=-1),
        torch.softmax(eve_logits, dim=-1),
        reduction=reduction,
    )
    b = torch.nn.functional.kl_div(
        torch.log_softmax(eve_logits, dim=-1),
        torch.softmax(adam_logits, dim=-1),
        reduction=reduction,
    )
    return (a + b) / 2.0
