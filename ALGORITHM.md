# How NoteRank computes handwriting similarity

NoteRank measures two properties of handwriting. **Contours** describe how the edges of the ink change direction. **Local patches** describe recurring details such as corners, loops and slant. Each page gets one vector for each property. The final score is the average of the two cosine similarities.

$$
S(A,B)=\tfrac12\,\cos(c_A,c_B)+\tfrac12\,\cos(\ell_A,\ell_B)
$$

Here $A$ and $B$ are the two samples. The contour vector $c$ has 1,024 entries and the local vector $\ell$ has 6,144. The scorer uses fixed learned parameters. It can compare two pages without consulting any other writer's pages, reading the words, or aligning corresponding letters.

[Run the scorer](README.md#compare-two-samples-locally) · [Read the implementation](noterank/compare.py) · [See the validation results](research/EXPERIMENTS.md)

## A worked example

Imagine a tiny version of the model with only two coordinates for each property. Suppose its contour vectors are $(3,4)$ and $(4,3)$, and its local vectors are $(1,0)$ and $(3,4)$. The cosine divides the dot product by both vector lengths.

$$
\cos(u,v)=\frac{\sum_i u_i v_i}{\sqrt{\sum_i u_i^2}\sqrt{\sum_i v_i^2}}
$$

| Comparison | Dot product | Lengths | Cosine |
|---|---:|---:|---:|
| Contours | 3 × 4 + 4 × 3 = 24 | 5 and 5 | 24 / 25 = 0.96 |
| Local patches | 1 × 3 + 0 × 4 = 3 | 1 and 5 | 3 / 5 = 0.60 |

The similarity is **(0.96 + 0.60) / 2 = 0.78**, displayed as **78%**. The local vector has six times as many coordinates in the full model, but each comparison still carries half the weight. The percentage expresses a score on a display scale. It gives no probability that one person wrote both pages.

## 1. Prepare one sample

[Image preparation](noterank/images.py) reads grayscale images. A folder of cropped lines counts as a single sample. The scorer pools the observations across those lines before it compares samples.

The algorithm estimates paper brightness with a morphological closing followed by a box blur. For pixel intensity $I$ and estimated paper brightness $P$, it computes $255 I / \max(P,64)$ in 8-bit arithmetic and sets values of 242 or higher to white. A Hough line detector finds long, nearly horizontal rules. The cleanup replaces likely rule pixels while retaining darker strokes.

To estimate writing height $h$, the scorer applies Otsu thresholding to the cleaned images and finds connected ink components. For component width $w_i$, height $h_i$ and area $a_i$, it keeps components satisfying

$$
h_i\ge4,\quad a_i\ge8,\quad h_i/15\le w_i\le5h_i.
$$

Sort the retained heights and take the first one for which the cumulative weight reaches half the total, using weight $\sqrt{a_i}$. This gives larger components more influence while limiting the effect of a single large ink mark. The estimate sets the scale of both the cleaned contour view and the local patches.

## 2. Count changes of direction

[Contour extraction](noterank/contours.py) uses two views of the same sample.

| View | Mask construction |
|---|---|
| Reduced | Resize the input to one third, apply Otsu thresholding and a 3 × 3 median filter. Dilate thin strokes when ink area divided by the number of horizontal and vertical mask changes falls below 1.15. Apply a cross-shaped opening. |
| Cleaned | Set the scale to $\operatorname{clip}(22/h,0.1,5)$. Resize at twice that scale, threshold and median-filter, then average down by two and retain pixels at or above 128 on a 0–255 scale. |

OpenCV traces outer and inner boundaries and keeps contours with at least 24 points. For a point $p_i=(x_i,y_i)$ on a contour, consider the incoming and outgoing displacements $k$ steps away. The scorer uses both $k=4$ and $k=9$. It skips the first and last $k$ points of each contour.

$$
u=p_i-p_{i-k},\qquad v=p_{i+k}-p_i
$$

$$
b(d)=\left\lfloor\frac{8}{\pi}\operatorname{atan2}(d_y,d_x)+\frac12\right\rfloor\bmod 16
$$

Each direction occupies one of 16 bins, spaced 22.5° apart. For each valid point, add one count to bin $16b(u)+b(v)$ of histogram $H_k$. For example, moving right and then down in image coordinates gives bins 0 and 4, so the pair increments entry 4. Going straight to the right increments entry 0. Retaining both directions preserves information about orientation as well as bending. These are directions along the visible outline. A scan does not tell us how the pen moved in time.

For every view and step size, sum counts across all regions of the sample, divide by their total and take the square root elementwise.

$$
q_{k,j}=\frac12\sqrt{\frac{H_k[j]}{\sum_{r=0}^{255}H_k[r]}}
$$

Concatenating the four 256-entry blocks in reduced-4, reduced-9, cleaned-4, cleaned-9 order gives a 1,024-entry row vector $x$. Each block has squared length $1/4$. Normalize counts before taking square roots so a page with twice as much identical writing does not get twice the weight.

### Why the contour correction matters

A writer can vary from page to page. The [training code](research/supplement/study/choose.py) estimates which directions in feature space tend to vary within writers. It stacks the differences between development queries and their matching reference vectors, using both normal and simulated ruled queries. Call that matrix $D$. Let its thin singular value decomposition be $D=U\operatorname{diag}(s_i)V^T$.

$$
\lambda=\frac{\sum_i s_i^2}{1024},\qquad
B=I+V\operatorname{diag}\left(\sqrt{\frac{\lambda}{\lambda+s_i^2}}-1\right)V^T
$$

$$
c=(x-\mu_B)B
$$

Here $\mu_B$ is the mean of the development reference vectors. Along a direction where $s_i^2=3\lambda$, the correction halves the centered coordinate. Directions perpendicular to the columns of $V$ are unchanged. This downweights variation that the training pairs showed could occur within one writer.

## 3. Describe local stroke shapes

[Patch extraction](noterank/patches.py) scales the cleaned images by $\operatorname{clip}(32/h,0.15,4.5)$. It detects SIFT keypoints with three octave layers, contrast threshold 0.05 and edge threshold 12. It retains sizes from 2.5 to 25 pixels, removes duplicate position and size pairs, and sets each keypoint angle to zero to preserve the writing's slant.

For each 128-entry SIFT descriptor $d$, the scorer computes RootSIFT and projects it into 64 dimensions. The square root operates element by element.

$$
r_j=\sqrt{\frac{d_j}{\max(1,\sum_i d_i)}},\qquad z=(r-\mu)P
$$

The [vocabulary trainer](research/supplement/study/local.py) samples up to 200 descriptors per development reference. It learns the mean $\mu$, the 64 leading principal directions in $P$, and 96 cluster centers by mini-batch k-means.

Every projected patch $z_i$ goes to its nearest center $C_j$. For each center, sum the offsets of all patches assigned to it. This pooling method is called VLAD.

$$
a_i=\arg\min_j\lVert z_i-C_j\rVert_2^2,\qquad
v_j=\sum_{i:\,a_i=j}(z_i-C_j)
$$

For example, patches that consistently fall on one side of a center leave a directional offset even if another page has the same number of patches in that cluster. An empty cluster contributes a zero block.

Concatenate the 96 blocks of 64 entries to obtain $v$. Apply a signed square root, normalize, then subtract the development mean $\mu_L$ of these normalized vectors.

$$
t=\operatorname{sign}(v)\sqrt{|v|},\qquad
\ell=\frac{t}{\max(\lVert t\rVert_2,10^{-12})}-\mu_L
$$

## 4. Combine the two comparisons

[The scorer](noterank/compare.py) divides each final vector by its own Euclidean length, takes a dot product for each branch, clips numerical roundoff to $[-1,1]$ and averages the results. Equivalently, in exact arithmetic, define the following unit vector.

$$
e=\frac{1}{\sqrt{2}}\left[\frac{c}{\lVert c\rVert_2},\,\frac{\ell}{\lVert\ell\rVert_2}\right]
\quad\Longrightarrow\quad S(A,B)=e_A e_B^T
$$

Swapping the samples leaves the score unchanged. Comparing a usable sample with itself gives 1 up to rounding. The scorer rejects missing contour counts, missing keypoints and nonfinite or near-zero final vectors. A failed comparison has no score.

| Stored array | Shape | Role |
|---|---:|---|
| `metric.npz` → `muB`, `B` | 1,024 and 1,024 × 1,024 | Contour centering and correction |
| `vocab.npz` → `mu`, `P`, `C` | 128, 128 × 64 and 96 × 64 | Patch centering, projection and cluster centers |
| `metric.npz` → `muL` | 6,144 | Local feature centering |

The [model files](noterank/model) stay fixed during comparison. The optional `--contours` diagnostic uses just the cleaned 512-entry histogram. Its value differs from the trained contour component of the full score.

## 5. From a score to a rank

A two-page comparison ends with $S$. In a gallery search, the rank of candidate $j$ is one plus the number of strictly higher unrounded scores. A tie shares rank. The **lead** is the difference between the two largest scores.

$$
\operatorname{rank}(j)=1+\sum_{i\ne j}\mathbf{1}[S_i>S_j],
\qquad \Delta=S_{(1)}-S_{(2)}
$$

For the right-hand exercise and the full note, the two highest similarities were approximately 0.5393435 and 0.3685716. Their difference was 0.1707719, or **17.08 percentage points**. This measures separation within that gallery. The [validation guide](research/EXPERIMENTS.md) explains what happened when the correct writer was included and when that writer was removed.
