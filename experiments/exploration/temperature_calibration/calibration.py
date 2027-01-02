"""Temperature scaling from complete candidate probabilities. No SciPy dependency."""
import numpy as np


def logsoftmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def entropy(z):
    lp = logsoftmax(z)
    return -(np.exp(lp)*lp).sum(1) / np.log(lp.shape[1])


def temperature(z, theta):
    a, b = theta
    if a==0:
        return np.full(len(z),np.exp(b))
    return np.exp(a*entropy(z)+b)


def scaled(z, theta):
    return logsoftmax(z / temperature(z, theta)[:, None])


def fit(z, y, adaptive=False):
    """Minimize mean NLL using exact gradients and damped Newton steps.

    Parameterization is log T = a * normalized_entropy + b.
    Start at the identity (or scalar optimum). Use backtracking for descent.
    """
    h = entropy(z)
    x = np.column_stack([h, np.ones_like(h)]) if adaptive else np.ones((len(y),1))
    u = np.array(fit(z,y)) if adaptive else np.zeros(1)
    indices = np.arange(len(y))

    def objective(v):
        t = x @ v
        if np.abs(t).max() > 12:
            return np.inf, None, None
        s = z*np.exp(-t)[:,None]
        lp = logsoftmax(s)
        p = np.exp(lp)
        mean = (p*s).sum(1)
        g = s[indices, y]-mean
        curvature = (p*(s-mean[:,None])**2).sum(1)-g
        return -lp[indices,y].mean(), x.T@g/len(y), (x.T*curvature)@x/len(y)

    for _ in range(100):
        loss, grad, hess = objective(u)
        if np.max(np.abs(grad)) < 1e-10:
            break
        floor = max(0., 1e-5-np.linalg.eigvalsh(hess)[0])
        step = np.linalg.solve(hess + floor*np.eye(len(u)), grad)
        step /= max(1., np.max(np.abs(step))/2)
        for k in range(36):
            delta = step*(0.5**k)
            if objective(u-delta)[0] <= loss-1e-4*(grad @ delta):
                u -= delta
                break
        else:
            break
    if np.max(np.abs(objective(u)[1])) > 1e-6:
        raise ArithmeticError('NLL optimization did not converge')
    return tuple(float(i) for i in u) if adaptive else (0.,float(u[0]))


def folds(y, seed=42, k=5):
    rng = np.random.default_rng(seed)
    result = np.empty(len(y),int)
    offset = 0
    for label in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y==label))
        if len(rows) < 2:
            raise ValueError('Class absent in training fold')
        result[rows] = (np.arange(len(rows))+offset)%k
        offset += len(rows)
    return result
