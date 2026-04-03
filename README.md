# Optimization-for-Data-Science
3

$$\begin{align} & \min_{x\in\mathbb{R}^n} f(x) \hspace{2cm} f(x) = \frac{1}{2}x^TQx - c^Tx \\& Q>0 \quad Q \text{ symmetric} \end{align}$$
- use BCGD with Gauss-S rule ($n$ blocks)
- use BCGD with randomized rule ($n$ blocks)
- use gradient descent method
with exact line search to solve this problem

**Remark**: gradient handling and exact line search cheap for BCGD with $n$ blocks.

Exact Line Search: 
$$\begin{align}& \alpha_k = -\frac{\nabla f(x_k)^Td_k}{d_k^TQd_k}\\& d_k = -U_i\nabla_if(x_k) = \begin{bmatrix}0 \\ \vdots\\ \nabla_if(x_n) \\ \vdots \\ 0\end{bmatrix} \\& \alpha_k = \frac{\nabla_i f(x_k)^2}{q_{ii}\nabla_if(x_k)^2} = \frac{1}{q_{ii}} \end{align}$$ where the partial derivative is in the $i$-th position.

- the $2$ BCGD have similar per iteration cost in this case
- similar rate for the strongly convex case (but in expectation for randomized BCGD)
- iteration cost much cheaper than classic gradient
