import numpy as np

def predict_logits(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    W: (10, 784)
    X: (B, 784)
    return: (B, 10)
    """
    return X @ W.T

def accuracy(W: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    logits = predict_logits(W, X)               # (B,10)
    y_hat = np.argmax(logits, axis=1)           # (B,)
    return float(np.mean(y_hat == y))

def loss_and_grad(
    W: np.ndarray,
    Xb: np.ndarray,
    Yb_oh: np.ndarray,
    lam: float,
) -> tuple[float, np.ndarray]:
    """
    Quadratic loss with Frobenius/L2 regularization (match handout):
      L = 1/2 ||Y - XW^T||^2 + (lam/2)||W||_F^2
    We return:
      loss (scalar), grad dL/dW with same shape as W (10,784)
    """
    B = Xb.shape[0]
    logits = predict_logits(W, Xb)              # (B,10)
    E = logits - Yb_oh                          # (B,10)

    # data loss: (1/2B) * sum ||E_i||^2  (use mean over batch for stability)
    data_loss = 0.5 * np.mean(np.sum(E * E, axis=1))

    # reg loss: (lam/2)||W||^2
    reg_loss = 0.5 * lam * float(np.sum(W * W))

    loss = data_loss + reg_loss

    # grad for data term:
    # logits = Xb @ W.T
    # d/dW = (E^T @ Xb) / B
    grad_data = (E.T @ Xb) / B                 # (10,784)
    grad = grad_data + lam * W                 # add reg gradient

    return loss, grad

def sgd_step(W: np.ndarray, grad: np.ndarray, lr: float) -> np.ndarray:
    return W - lr * grad

def sgd_minibatch(N: int, B: int, rng: np.random.Generator) -> np.ndarray:
    # with replacement, as in handout
    return rng.integers(low=0, high=N, size=B, endpoint=False)
