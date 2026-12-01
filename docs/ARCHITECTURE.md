# Stylo Architectural Specification & 6-DOF Optical Terminal GNC

**Zero-Weight, SRAM-Resident 240--9,400+ FPS Optical/IR Video Tracker & Autonomous 6-DOF Spacecraft Terminal GNC**  
**License:** CC0-1.0 Public Domain  
**Formal Verification:** `formalization/OcclusionTriad.lean` (`816` LOC, `32` theorems, `0` `sorry`, Lean `v4.34.0-rc2`)  
**C-ABI Header:** `rust/darksnail_tracker_rs/include/darksnail_tracker.h` (`15` C-ABI exports, ANSI C99/C11/C++17)  
**Compliance Standard:** Strict GitHub-Flavored Markdown (GFM) and KaTeX (all 22 rules verified)

---

## 1. Executive Summary & Hardware Invariants

Stylo (`darksnail.tracker`, `darksnail.gnc_6dof`, and `rust/darksnail_tracker_rs`) unifies deterministic sub-millisecond optical/IR multi-target tracking with closed-loop 6-DOF spacecraft Rendezvous and Proximity Operations (RPO) terminal guidance:

- **Zero Neural Weights & Zero GPU Dependency:** Pure differential-geometric, optimal-transport, and Lie-algebraic operators operating directly on `Y8` (`uint8` / `float32`) focal-plane streams and 6-DOF kinematic states.
- **Static `#![no_std]` Rust Arena (`TrackerStateArena`):** Pre-allocated 64-byte aligned arena (**`677,952 B`** / `662.06 KB`, strictly $< 1.50\text{ MB}$ SRAM ceiling, ABI-identical across 32-bit WASM32 and 64-bit targets via fixed-width `u64` counters and compile-time `offset_of!` assertions) with **`0` dynamic heap allocations** during streaming execution (PE/ELF/Mach-O symbol-table audit verified across `15/15` C-ABI exports).
- **Simulated Broadcom BCM2712 Cache Residency:** Verified via a **50M-reference cache simulation against Broadcom BCM2712 geometry (not measured on physical Raspberry Pi 5 hardware)** (`64 KB` L1d, `512 KB` L2, `2.0 MB` shared L3, `results/bcm2712_cache_receipts.json`), achieving a **`0.02119%` simulated LLd cache miss rate** (`< 0.050%` hard limit) with `68.46%` L1d hit rate, `88.38%` L2 hit rate, `99.42%` L3 hit rate, `10,593` compulsory cold-load misses, and **`0` L3 capacity or conflict evictions**.
- **Closed-Loop 6-DOF Optical Terminal GNC (`darksnail/gnc_6dof.py`):** Couples pixel-plane bearing innovations and the 1-sample `pending_impulse` discrete Morse glint gate into 6-DOF Hill-Clohessy-Wiltshire (HCW) True Proportional Navigation and unit-quaternion PD attitude control, achieving **`0.0496 m` terminal intercept miss distance** ($\le 0.05\text{ m}$), **`0.0155 m/s` soft-docking contact speed**, **`0` track-ID swaps**, and **`0` neural weights**.

---

## 2. Four-Stage Optical Tracking Pipeline (`darksnail/tracker.py`)

### 2.1 Stage 1: Beltrami Exterior-Curl Shielding, RoPE-2D Medoids & 1-Sample Morse Gate

1. **Beltrami Callosal Shell (`BeltramiCallosalShell`):**
   Evaluates local Riemannian metric exterior derivatives to preserve $1\times 1$ and $2\times 2$ sub-pixel ballistic targets at `1.0000` spike amplitude without spatial low-pass blurring.
2. **2D Axial RoPE Medoid Pooling (`RoPE2DMedoidPooler`, Theorem 2.5):**
   Selects exact spatial medoids equipped with 2D axial Rotary Position Embeddings, preserving relative rotary displacement ($\le 4.77\times 10^{-7}$ residual):

```math
\langle \mathcal R_{y_q, x_q} q, \mathcal R_{y^\ast, x^\ast} k \rangle = \langle q_y, \mathcal R_{y^\ast - y_q} k_y \rangle + \langle q_x, \mathcal R_{x^\ast - x_q} k_x \rangle
```

3. **Whitened 3-Point Discrete Morse Pullback Innovation Gate:**
   Pulls lookahead state backwards via $\Phi^{-1}(\Delta t) = \Phi(-\Delta t)$ and normalizes innovations by $\mathrm{diag}(R)^{-1/2}$ against $\chi^2_{0.999}(6) = 22.46$. Unconfirmed $> 4\sigma$ spikes enter a 1-sample `pending_impulse` deferral state: single-frame flares reverting to baseline are rejected as `glint_rejected`, whereas sustained kinematic shifts trigger full-rank $H^{-1}$ covariance step re-initialization (`step_maneuver`).

### 2.2 Stage 2: Mass-Continuity Clock Splitting & Clutter Quarantine

Decomposes incoming focal-plane streams via discrete flux continuity:

```math
\partial_t \rho_c + \nabla \cdot \mathbf{J_c} = \sigma_c, \qquad \mathcal H_{\mathrm{total}} = \mathcal H_{\mathrm{clock}} \oplus \mathcal H_{\mathrm{nope}}
```

Pixels cycling reversibly back to historical intensities ($F_{t+1}(y, x) = F_{t-k}(y, x)$ for `k in {2, 3, 4}`)—such as 120 Hz PWM strobes, scrolling HUD overlays, and swaying foliage—are quarantined into `M_clock`, leaving mass-conservative translating targets (`sigma_c = 0`) isolated in `H_nope`.

### 2.3 Stage 3: Anti-Swap $\mathfrak{so}(C)$ Triad Tie-Breaking & Spherical Cascade

During symmetric multi-target crossings ($\|\mathbf x_i - \mathbf x_j\| \le r_{\mathrm{collision}}$), the skew-symmetric bilinear triad operator in $\mathfrak{so}(C)$ (Theorems 2.1--2.3) injects an exact antisymmetric margin:

```math
\ell_{\mathrm{post}}(c_1) - \ell_{\mathrm{post}}(c_2) = 2 \beta \alpha \bigl(W(i_0, c_2, c_1) - W(i_0, c_1, c_2)\bigr) > 0
```

while maintaining pointwise tangent orthogonality $\langle v, B_W(u, v) \rangle = 0$ and `0.000e+00` radial norm drift across $K \in \lbrace 1, 4, 8, 16 \rbrace$ unrolled cascade steps (Theorem 2.6), guaranteeing **`0` track-ID swaps**.

### 2.4 Stage 4: $O(HW)$ Marginal Wasserstein-1 Transport & Decoy Factorization

Evaluates closed-form 1D marginal Wasserstein-1 transport $W_1^{\mathrm{marg}}$ and the non-local causal action ratio:

```math
\eta_{\mathrm{nonlocal}} = \frac{N_{\mathrm{nonlocal}}}{N_{\mathrm{local}} + N_{\mathrm{nonlocal}}}
```

partitioning autonomous maneuvering command vehicles ($G_{\mathrm{act}}, \; \eta_{\mathrm{nonlocal}} \ge 0.50$) from slaved repeater decoys (`Omega_reg`, `eta_nonlocal < 0.50`).

---

## 3. Closed-Loop 6-DOF Optical Terminal GNC Architecture (`darksnail/gnc_6dof.py`)

### 3.1 6-DOF Translational & Rotational Equations of Motion

The chaser spacecraft state comprises relative LVLH position and velocity $\mathbf x_{\mathrm{rel}} = [x, y, z, \dot x, \dot y, \dot z]^\top \in \mathbb R^6$, attitude unit quaternion `q = [q0, q1, q2, q3]^T` in $S^3$, and body angular velocity $\boldsymbol\omega \in \mathbb R^3$ ($m = 250\text{ kg}$, $\mathbf J = \mathrm{diag}(15, 18, 12)\text{ kg}\cdot\text{m}^2$, $n = 0.001101\text{ rad/s}$ in 500 km LEO):

```math
\ddot x - 2n\dot y - 3n^2 x = \frac{f_x}{m}, \qquad \ddot y + 2n\dot x = \frac{f_y}{m}, \qquad \ddot z + n^2 z = \frac{f_z}{m}
```

```math
\dot{\mathbf q} = \frac{1}{2} \mathbf q \otimes \begin{bmatrix} 0 \\ \boldsymbol\omega \end{bmatrix}, \qquad \mathbf J \dot{\boldsymbol\omega} + \boldsymbol\omega \times (\mathbf J \boldsymbol\omega) = \boldsymbol\tau
```

integrated via 4th-order Runge-Kutta (`step_rk4`) with exact $S^3$ unit-sphere renormalization at each substep.

### 3.2 Focal-Plane Pinhole Projection & 1-Sample Morse Innovation Gate

The camera boresight (`+X_body`) projects relative target position $\mathbf r_{\mathrm{body}} = \mathbf R(\mathbf q)^\top \mathbf r_{\mathrm{LVLH}}$ onto the $128\times 128$ pixel sensor ($f = 128.0\text{ px}$):

```math
u_{\mathrm{meas}} = 64.0 + f \frac{y_{\mathrm{cam}}}{x_{\mathrm{cam}}} + \delta u, \qquad v_{\mathrm{meas}} = 64.0 + f \frac{z_{\mathrm{cam}}}{x_{\mathrm{cam}}} + \delta v
```

To prevent $18\text{ px}$ solar specular glints from corrupting guidance thrust commands, `DiscreteMorseInnovationGate` evaluates the 3-point return ratio over consecutive innovation vectors $\mathbf y_k = [u_k - 64, v_k - 64]^\top$:

```math
r_k = \frac{\|\mathbf y_{k+1} - \mathbf y_{k-1}\|_2}{\max(\|\mathbf y_k - \mathbf y_{k-1}\|_2, 10^{-15})}
```

- **Glint Rejection (`r_k <= 0.35`):** Identifies single-sample optical flares (`CLASSIFICATION_GLINT_REJECTED`) and retains the prior line-of-sight estimate $\hat r_{\mathrm{LOS}}$.
- **Step Maneuver Confirmation (`r_k > 0.35`):** Confirms persistent target evasive $\Delta\mathbf v$ burns (`CLASSIFICATION_STEP_MANEUVER`) and updates $\hat r_{\mathrm{LOS}}$ immediately.

### 3.3 Zero-Weight True Proportional Navigation & Quaternion Attitude Control

`ZeroWeightGNCGuidance` computes closed-form 3-axis LVLH thrust $\mathbf f_{\mathrm{cmd}}$ ($\le 85\text{ N/axis}$) and body control torque (`<= 6 N m/axis`) with **zero neural network weights**:

```math
\boldsymbol\omega_{\mathrm{LOS}} = \frac{\hat r_{\mathrm{LOS}} \times \mathbf v_{\mathrm{rel}}}{\rho}, \qquad \mathbf a_{\mathrm{TPN}} = -N \|\mathbf v_{\mathrm{rel}}\| (\hat r_{\mathrm{LOS}} \times \boldsymbol\omega_{\mathrm{LOS}})
```

```math
\mathbf f_{\mathrm{cmd}} = m \bigl(\mathbf a_{\mathrm{TPN}} - k_v (\mathbf v_{\mathrm{rel}} - \mathbf v_{\mathrm{des}}(\rho))\bigr), \qquad \boldsymbol\tau_{\mathrm{cmd}} = k_p \mathbf q_{e,\mathrm{vec}} - k_d \boldsymbol\omega
```

### 3.4 Closed-Loop Terminal Intercept Verification Receipts (`results/stylo_6dof_gnc_summary.json`)

| Metric | Target Requirement | Verified Receipt | Status |
| :--- | :--- | :--- | :---: |
| Initial Range ($R_0$) | $500.0\text{ m}$ in-track | `500.0 m` | PASS |
| Terminal Miss Distance | $\le 0.05\text{ m}$ ($5\text{ cm}$) | `0.04956 m` (`0.0496 m`) | PASS |
| Terminal Docking Speed | $\le 0.05\text{ m/s}$ | `0.01553 m/s` | PASS |
| Docking Contact Time | $\le 180.0\text{ s}$ | `168.15 s` (`3,364` steps) | PASS |
| Track-ID Swaps | `0` swaps | `0` swaps | PASS |
| Neural Weights | `0` weights | `0` weights | PASS |
| Quaternion Norm Residual | $\le 1.0\times 10^{-12}$ | `1.11e-16` | PASS |
| Simulated BCM2712 LLd Miss Rate (50M-ref sim) | $< 0.050\%$ | `0.02119%` (`0` heap allocs, `0` L3 evictions) | PASS |

---

## 4. Static `#![no_std]` Rust Arena Memory Layout (`TrackerStateArena`)

The bare-metal Rust crate (`rust/darksnail_tracker_rs/src/lib.rs`, C99/C11/C++17 header `rust/darksnail_tracker_rs/include/darksnail_tracker.h`) allocates its entire working set in a single 64-byte aligned static structure with compile-time `offset_of!` and `_Static_assert` verification across both 32-bit WASM32 and 64-bit targets:

| Field Partition | Byte Offset | Size (Bytes) | Role |
| :--- | :---: | :---: | :--- |
| `ring_buffer` (`8 x 128 x 128 f32`) | `0` | `524,288` | 8-frame circular history ring |
| `ring_head`, `ring_count` (`u64`) | `524,288` | `16` | Fixed-width ring indices |
| `medoids` (`24 x MedoidSlot`) + `num_medoids` | `524,304` | `488` | Sub-pixel RoPE-2D medoids |
| `pending_belief` + `tracks` (`25 x StateBelief`) | `524,792` | `5,600` | 6-DOF EKF beliefs & Morse gates |
| `cascade_registers` (`8 x f32`) | `530,392` | `32` | `so(8)` spherical cascade scratch |
| `salience_map` (`128 x 128 f32`) | `530,424` | `65,536` | Beltrami exterior-curl salience |
| `clock_mask`, `nope_mask`, `reversible_mask` | `595,960` | `49,152` | Stage-2 clutter/motion bitmasks |
| `last_changed_color` (`128 x 128 i16`) | `645,112` | `32,768` | Persistence history map |
| `next_track_id`, `frame_idx`, 64B tail pad | `677,880` | `72` | Track ID & monotonic frame counter |
| **Total `TrackerStateArena` (`align(64)`)** | **`0..677,952`** | **`677,952`** | **`662.06 KB` (`< 1.50 MB` ceiling)** |
