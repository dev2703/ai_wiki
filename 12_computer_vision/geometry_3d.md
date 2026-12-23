# 3D Vision Geometry
> Scope: pinhole cameras, two-view geometry, triangulation and PnP, monocular depth and point clouds, NeRF volume rendering, 3D Gaussian splatting · **Related:** [vision_transformers.md](vision_transformers.md) · [self_supervised.md](self_supervised.md) · [linear_algebra.md](../00_math/linear_algebra.md)

### Pinhole Camera Model, Intrinsics, and Extrinsics

**What:** A pinhole camera maps a 3D point to a pixel in two steps. Extrinsics $(R, t)$ move world coordinates into the camera frame; intrinsics $K$ apply focal lengths and the principal point after division by depth. Lens distortion acts between the two.

**Why/When:** Underlies calibration, AR, robot hand-eye transforms, 3D reconstruction and every NeRF or splatting data loader.

**Key eq:** World-to-camera extrinsics, OpenCV axes (+x right, +y down, +z forward), depth $z_c$:

```math
z_c \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K (R X_w + t), \qquad K = \begin{bmatrix} f_x & s & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}, \qquad C = -R^{\top} t
```

**Example:**

```python
import numpy as np
K = np.array([[800., 0, 320], [0, 800, 240], [0, 0, 1]])
R, t = np.eye(3), np.array([0., 0., 5.])           # world-to-camera
Xc = R @ np.array([1.0, 0.5, 0.0]) + t
uvw = K @ Xc
print((uvw[:2] / uvw[2]).tolist(), (0 - R.T @ t).tolist())   # [480.0, 320.0] [0.0, 0.0, -5.0]
xn = Xc[:2] / Xc[2]; k1 = -0.2                     # barrel distortion on normalized coords
print((K[:2, :2] @ (xn * (1 + k1 * xn @ xn)) + K[:2, 2]).round(2).tolist())  # [478.4, 319.2]
Ks = np.diag([0.5, 0.5, 1]) @ K                    # image resized to half
print(float(Ks[0, 0]), float(Ks[0, 2]))  # 400.0 160.0
```

**Gotchas & Edge Cases:**

- **$t$ is not the camera position:** with world-to-camera extrinsics the center is $-R^{\top} t$. Confusing the two places cameras on the wrong side of the scene.
- **Check which direction a pose file stores:** camera-to-world matrices must be inverted as $(R^{\top}, -R^{\top} t)$ before projecting.
- **Axis conventions differ:** OpenCV looks down +z with y down; OpenGL and NeRF synthetic data look down -z with y up. Right-multiply a camera-to-world matrix by `diag(1, -1, -1, 1)` to convert.
- **Resize and crop change $K$:** scale focal lengths and principal point on resize; subtract the offset from the principal point on crop.
- **Pixel-center convention shifts results:** if integer coordinates are pixel centers, resizing by $s$ gives $c' = s(c + 0.5) - 0.5$, not $sc$ as in the edge-origin convention.
- **Points behind the camera still project:** negative $z_c$ yields a plausible pixel. Mask $z_c \le 0$ before dividing.
- **Distortion applies to normalized coordinates:** not to pixels. Radial polynomials are only valid inside the calibrated field of view and can fold outside it.
- **Undistortion has no closed form:** it is solved iteratively, and wide-angle or fisheye lenses need their own model.
- **Calibration needs varied views:** planar targets seen only fronto-parallel cannot separate focal length from distance. Tilt the board, fill the corners and inspect reprojection error.
- **Order is $(u, v)$ but arrays are `[v, u]`:** swapping them works on square test images and fails elsewhere.

**See:** [Matrix Multiplication and Transpose](../00_math/linear_algebra.md#matrix-multiplication-and-transpose) · [Special Matrices](../00_math/linear_algebra.md#special-matrices) · [Epipolar Geometry, Triangulation, and PnP](#epipolar-geometry-triangulation-and-pnp) · **Learn more:** [Pinhole camera model](https://en.wikipedia.org/wiki/Pinhole_camera_model) · [OpenCV Camera Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)

---

### Epipolar Geometry, Triangulation, and PnP

**What:** Two views of a static point satisfy the epipolar constraint: its match lies on a line in the other image. Triangulation recovers the 3D point from matches and known poses. Perspective-n-Point (PnP) recovers camera pose from known 3D-to-2D correspondences.

**Why/When:** The core of structure-from-motion, visual SLAM, stereo, visual localization and marker-based robot pose estimation.

**Key eq:** Relative motion $X_2 = R X_1 + t$, pixels $x_1, x_2$ in homogeneous form:

$$
x_2^{\top} F x_1 = 0, \qquad F = K_2^{-\top} E K_1^{-1}, \qquad E = [t]_{\times} R
$$

**Example:**

```python
import numpy as np
K = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]]); R, t = np.eye(3), np.array([-1., 0, 0])
X = np.array([0.5, 0.2, 4.0]); x1 = K @ X / X[2]; x2 = K @ (R @ X + t) / X[2]
tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
F = np.linalg.inv(K).T @ tx @ R @ np.linalg.inv(K)
print(x1[:2].tolist(), x2[:2].tolist(), bool(abs(x2 @ F @ x1) < 1e-9))  # [382.5, 265.0] [257.5, 265.0] True
P1, P2 = K @ np.c_[np.eye(3), np.zeros(3)], K @ np.c_[R, t]
A = np.stack([x[i] * P[2] - P[i] for x, P in ((x1, P1), (x2, P2)) for i in (0, 1)])  # DLT
Xh = np.linalg.svd(A)[2][-1]                      # smallest right singular vector
print((Xh[:3] / Xh[3]).round(3).tolist())  # [0.5, 0.2, 4.0]
```

**Gotchas & Edge Cases:**

- **Monocular scale is unobservable:** $E$ fixes rotation and translation direction only. Metric scale needs a known baseline, object size, IMU or depth.
- **Four decompositions of $E$:** keep the one that puts triangulated points in front of both cameras.
- **Pure rotation and planar scenes degenerate:** with zero baseline there is no depth, and coplanar points do not determine $F$. Fit a homography and compare.
- **Small baseline, large depth error:** nearly parallel rays make depth extremely sensitive to pixel noise. Filter by parallax angle.
- **Normalize before the eight-point algorithm:** raw pixel coordinates make the system badly conditioned. Center and scale the points, then denormalize, and enforce rank 2.
- **DLT minimizes algebraic error:** refine with reprojection error (bundle adjustment) when noise matters.
- **Outliers need RANSAC:** one bad match can ruin a least-squares fit. Set the inlier threshold in pixels and match it to the image scale.
- **PnP has minimal-case ambiguity:** three points give up to four poses; add a fourth. Collinear points are degenerate, and coplanar targets can flip.
- **Solver conventions differ:** OpenCV `solvePnP` returns a Rodrigues vector and translation mapping object to camera, not the camera pose in the world.
- **Order matters in $x_2^{\top} F x_1$:** swapping images requires $F^{\top}$, and using pixels with $E$ instead of normalized rays gives nonzero residuals.

**See:** [SVD and Low-Rank Approximation](../00_math/linear_algebra.md#svd-and-low-rank-approximation) · [Linear Systems, Least Squares, and Pseudoinverse](../00_math/linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · [Pinhole Camera Model, Intrinsics, and Extrinsics](#pinhole-camera-model-intrinsics-and-extrinsics) · **Learn more:** [Epipolar geometry](https://en.wikipedia.org/wiki/Epipolar_geometry) · [Perspective-n-Point](https://en.wikipedia.org/wiki/Perspective-n-Point)

---

### Monocular Depth Estimation and Point Clouds

**What:** Monocular depth networks predict per-pixel depth from one image, relying on learned cues. Relative models such as MiDaS predict inverse depth only up to scale and shift; metric models predict meters. Back-projecting depth through the intrinsics gives a point cloud.

**Why/When:** Robotics obstacle reasoning, image editing, 3D reconstruction initialization and conditioning for generative models.

**Key eq:** Back-projection with z-depth $z$, and affine alignment of predicted disparity $\hat d$ to metric depth; stereo uses focal $f$ and baseline $B$:

$$
X_c = z K^{-1} [u, v, 1]^{\top}, \qquad \frac{1}{z} \approx a \hat d + b, \qquad z_{\mathrm{stereo}} = \frac{f B}{\mathrm{disparity}}
$$

**Example:**

```python
import numpy as np
pred = np.array([0.9, 0.5, 0.3, 0.1])                    # relative inverse depth
z_gt = np.array([1.0, 1 / 0.6, 2.5, 5.0])                # meters
a, b = np.linalg.lstsq(np.c_[pred, np.ones(4)], 1 / z_gt, rcond=None)[0]
print(round(float(a), 3), round(float(b), 3), (1 / (a * pred + b)).round(2).tolist())  # 1.0 0.1 [1.0, 1.67, 2.5, 5.0]
u, v, f, cx, cy = 420, 340, 500.0, 320, 240
P = 2.0 * np.array([(u - cx) / f, (v - cy) / f, 1.0])    # z-depth 2 m
print(P.tolist(), round(float(np.linalg.norm(P)), 3))    # [0.4, 0.4, 2.0] 2.078
```

**Gotchas & Edge Cases:**

- **Relative output is not meters:** it has unknown scale and shift in inverse-depth space. Back-projecting it directly warps planes into curved surfaces.
- **Align in disparity space:** fit $a$ and $b$ against $1/z_{\mathrm{gt}}$, then invert. Scale-only alignment in depth space cannot undo a shift.
- **Larger usually means closer:** inverse-depth models invert the ordering of depth models. Check the sign before thresholding.
- **Near-zero disparity explodes:** sky and far regions give huge or negative depth. Clamp the denominator and mask invalid pixels.
- **z-depth is not ray length:** the point above has z of 2 m but lies 2.078 m from the camera. Mixing the two bends flat walls.
- **Metric depth depends on focal length:** a model trained on one camera can be biased on another or after cropping.
- **Interpolation creates flying pixels:** bilinear resizing across depth edges invents points between foreground and background. Use nearest for ground truth and filter edges.
- **Missing sensor depth is often 0:** mask zeros and keep units straight (16-bit PNG millimeters vs meters).
- **Metrics hide alignment:** AbsRel and $\delta \lt 1.25$ accuracy after per-image alignment do not show metric accuracy. State the alignment and depth cap.
- **Training mixed datasets needs invariant losses:** MiDaS uses scale-and-shift-invariant losses with trimming of large residuals; Depth Anything adds large-scale pseudo-labeled images.

**See:** [Pinhole Camera Model, Intrinsics, and Extrinsics](#pinhole-camera-model-intrinsics-and-extrinsics) · [Non-Contrastive Self-Distillation with BYOL and DINO](self_supervised.md#non-contrastive-self-distillation-with-byol-and-dino) · [Linear Systems, Least Squares, and Pseudoinverse](../00_math/linear_algebra.md#linear-systems-least-squares-and-pseudoinverse) · **Learn more:** [MiDaS](https://arxiv.org/abs/1907.01341) · [Depth Anything](https://arxiv.org/abs/2401.10891)

---

### Neural Radiance Fields and Volume Rendering

**What:** A neural radiance field (NeRF) is a network mapping a 3D position and view direction to density and color. A pixel is rendered by integrating samples along its camera ray, so posed photographs train the scene by photometric error. Each model fits one scene.

**Why/When:** Novel view synthesis and 3D reconstruction from calibrated images; its compositing equation also drives Gaussian splatting.

**Key eq:** Density $\sigma_i$, sample spacing $\delta_i$, transmittance $T_i$, color $c_i$, encoding $\gamma$ with $L$ frequency bands:

$$
C = \sum_i T_i \alpha_i c_i, \qquad \alpha_i = 1 - e^{-\sigma_i \delta_i}, \qquad T_i = \prod_{j \lt i} (1 - \alpha_j)
$$

$$
\gamma(p) = \left( \sin(2^k \pi p), \ \cos(2^k \pi p) \right)_{k=0}^{L-1}
$$

**Example:**

```python
import torch
sigma = torch.tensor([0.0, 2.0, 10.0, 5.0]); delta = 0.5
color, z = torch.tensor([0.0, 0.2, 1.0, 0.5]), torch.tensor([1.0, 1.5, 2.0, 2.5])
alpha = 1 - torch.exp(-sigma * delta)
T = torch.cumprod(torch.cat([torch.ones(1), 1 - alpha[:-1]]), 0)   # exclusive product
w = T * alpha
show = lambda v: [round(x, 4) for x in v.tolist()]
print(show(alpha))  # [0.0, 0.6321, 0.9933, 0.9179]
print(show(w))  # [0.0, 0.6321, 0.3654, 0.0023]
C, D, acc = (w * color).sum(), (w * z).sum(), w.sum()
print(round(C.item(), 4), round(D.item(), 4), round(acc.item(), 4))  # 0.493 1.6847 0.9998
```

**Gotchas & Edge Cases:**

- **Transmittance is exclusive:** $T_i$ uses only earlier samples. An inclusive `cumprod` darkens every pixel.
- **Scale $\delta_i$ by ray length:** if directions are not unit vectors, multiply spacing by the direction norm or density becomes view dependent.
- **Keep density non-negative:** apply ReLU or softplus to raw output. A dead ReLU at initialization leaves the whole scene empty.
- **Weights need not sum to 1:** composite a background as $C + (1 - \sum_i w_i) c_{\mathrm{bg}}$. Without that term empty rays render black, so training on white-background data adds spurious density to explain the white pixels.
- **Expected depth can land in empty space:** with two surfaces on a ray, $\sum_i w_i z_i$ falls between them. Divide by accumulated weight or use the median.
- **Positional encoding is required for detail:** raw coordinates give blurry results. Too many frequencies overfit sparse views; the paper uses $L = 10$ for position and 4 for direction.
- **View direction enters late:** density depends on position only, otherwise geometry can cheat to explain each view.
- **Near and far bounds matter:** surfaces outside them cannot be represented, and loose bounds waste samples. Unbounded scenes need reparameterization.
- **Pose errors blur everything:** the model cannot fix bad calibration unless poses are optimized too.
- **Sampling is the cost:** the original uses 64 coarse and 128 extra fine samples per ray, so rendering needs over 100 million network queries for an 800×800 image.

**See:** [Monte Carlo and Importance Sampling](../00_math/probability_stats.md#monte-carlo-and-importance-sampling) · [Perceptron and MLP](../02_deep_learning/nn_basics.md#perceptron-and-mlp) · [3D Gaussian Splatting and Differentiable Rasterization](#3d-gaussian-splatting-and-differentiable-rasterization) · **Learn more:** [NeRF](https://arxiv.org/abs/2003.08934)

---

### 3D Gaussian Splatting and Differentiable Rasterization

**What:** 3D Gaussian splatting (3DGS) represents a scene as anisotropic Gaussians, each with position, scale, rotation, opacity and view-dependent color. A rasterizer projects them to 2D ellipses, sorts by depth and alpha-composites. Gradients optimize the parameters while Gaussians are cloned, split and pruned.

**Why/When:** Real-time novel view synthesis, scene capture, simulation assets and SLAM maps, where NeRF rendering is too slow.

**Key eq:** Covariance from rotation $R$ and diagonal scale $S$; projection uses view rotation $W$ and the Jacobian $J$ of the perspective map:

$$
\Sigma = R S S^{\top} R^{\top}, \qquad \Sigma' = J W \Sigma W^{\top} J^{\top}, \qquad C = \sum_i c_i \alpha_i \prod_{j \lt i} (1 - \alpha_j)
$$

**Example:**

```python
import numpy as np
q = np.array([1.0, 0, 0, 1.0]); w, x, y, z = q / np.linalg.norm(q)   # (w,x,y,z): 90 deg about z
R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
              [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
S = np.diag(np.exp(np.log([0.2, 0.1, 0.05])))                        # scales stored as logs
J = np.array([[250.0, 0, 0], [0, 250.0, 0]])                         # f=500, center at depth 2
cov = J @ R @ S @ S.T @ R.T @ J.T                                    # camera frame: W = I
print(np.diag(cov).round(1).tolist())                                # [625.0, 2500.0]
alpha, c = np.array([0.6, 0.9]), np.eye(3)[[0, 2]]                   # red in front of blue
print((np.r_[1, np.cumprod(1 - alpha)[:-1]] * alpha @ c).round(2).tolist())  # [0.6, 0.0, 0.36]
```

**Gotchas & Edge Cases:**

- **Optimize factors, not $\Sigma$:** gradient steps on a raw matrix can leave the positive semi-definite cone. Use scale and quaternion.
- **Stored values are unactivated:** checkpoints typically hold log-scales, opacity logits and unnormalized quaternions. Apply `exp`, sigmoid and normalization on load.
- **Quaternion order differs:** $(w, x, y, z)$ vs $(x, y, z, w)$ across libraries rotates every ellipsoid wrongly without any error.
- **Projection is a local linearization:** the Jacobian approximation degrades for large Gaussians, wide fields of view and points near the camera.
- **Sorting is per center and tile:** it is approximate for intersecting Gaussians and causes popping as the view moves.
- **Densification drives memory:** clone and split thresholds control the count, which can reach millions. With degree-3 spherical harmonics each Gaussian has 59 floats.
- **Opacity reset is deliberate:** the paper periodically lowers opacities so unneeded floaters can be pruned. Expect a temporary loss spike.
- **Initialization matters:** training starts from structure-from-motion points; random initialization is weaker, especially for backgrounds.
- **Good renders are not good geometry:** Gaussians need not lie on surfaces, so extracted meshes and depth can be poor.
- **View extrapolation fails:** far from training cameras, spherical harmonics and floaters produce artifacts that test views along the capture path never reveal.

**See:** [Neural Radiance Fields and Volume Rendering](#neural-radiance-fields-and-volume-rendering) · [Jacobian and Matrix Calculus](../00_math/calculus_autodiff.md#jacobian-and-matrix-calculus) · [Special Matrices](../00_math/linear_algebra.md#special-matrices) · **Learn more:** [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)
