# Exact planar Delaunay triangulation

## Problem Background

A Delaunay triangulation connects scattered samples into a mesh for interpolation and gives the planar dual of the Voronoi diagram. The task returns all bounded faces on integer coordinates. One wrong predicate sign can change the connectivity of the mesh.

The two timing groups exercise different geometry. The first combines dense clusters at several scales with sparse background sites. The second follows two curved boundary bands, where long, thin triangles can have circumcenters far outside the data. Each group spans three increasing sizes. The holdouts change the density profiles as well as the sizes.

The generator enforces general position without testing all triples and quadruples. Modulo the prime $q=262147$, each site has coordinates $(ar+b,cr^2+d)$ with $ac\ne0$ and a distinct $r\in\{1,\ldots,65535\}$. Rounding each target to its nearest prescribed residues moves each coordinate by at most $\lfloor q/2\rfloor$. The orientation determinant reduces to a nonzero multiple of a Vandermonde determinant. For the circle determinant, column operations on $1,x,y,x^2+y^2$ leave powers $0,1,2,4$ of $r$ up to nonzero factors. This determinant is the Vandermonde times the sum of the four parameters. That sum is positive and less than $q$. Thus neither determinant can vanish over the integers.

## Mathematical Certificate

For $n$ sites the verifier constructs the counterclockwise convex hull by monotone chains. With $h$ hull vertices, it requires $F=2n-h-2$ positively oriented triangular faces. It rejects repeated directed edges and requires each interior edge to occur in both directions. The unpaired directed edges must match the computed hull exactly. These counts give $3F=2E-h$ and $n-E+F=1$. At each site the directed neighbor links must form a single cycle, or a single path between its hull neighbors. The verifier also compares the total signed double area to the hull's shoelace sum.

To see why the faces cover the hull exactly, take any point off the edges. Each counterclockwise triangle contributes winding number one inside and zero outside. Opposite edge pairs cancel, leaving precisely the winding number of the convex hull. Thus the number of covering faces is one inside and zero outside. General position rules out vertices in the interiors of edges.

For each interior edge $(a,b)$ shared by $(a,b,c)$ and $(b,a,d)$, the verifier requires the determinant with rows $(x_i,y_i,x_i^2+y_i^2,1)$ in order $a,b,c,d$ to be nonpositive. This local condition on every edge of a triangulation is equivalent to the global empty-circle property by Lemmas 8.1 and 8.4 of L. Guibas and J. Stolfi, [*Primitives for the Manipulation of General Subdivisions and the Computation of Voronoi Diagrams*](https://doi.org/10.1145/282918.282923), *ACM Transactions on Graphics* **4**(2), 74–123 (1985).

All predicates and area sums use Python integers. The hull sort takes $O(n\log n)$ time and the remaining checks take a linear number of dictionary operations with $O(n)$ storage. Verification uses no reference output, tolerance or sampling.

## Baseline & Algorithmic Headroom

The C++17 baseline uses incremental cavity retriangulation following D. F. Watson, [*Computing the n-dimensional Delaunay tessellation with application to Voronoi polytopes*](https://doi.org/10.1093/comjnl/24.2.167), *The Computer Journal* **24**(2), 167–172 (1981). It treats visible hull edges as exterior conflicts, avoiding artificial enclosing vertices. Opposite edges of the deleted faces cancel in buckets keyed by endpoint, leaving the boundary to join to the new site.

The baseline scans packed bounding boxes in blocks. For a circumcenter offset $(u,v)/D$ from a vertex, the radius is bounded above by $(\max(|u|,|v|)+\min(|u|,|v|)/2)/D$. Rounding this bound outward and mapping both endpoints and queries monotonically into 16-bit cells cannot discard a conflict. Surviving candidates receive an exact determinant test. Coordinate differences have magnitude below $2^{30}$, so squared lengths and cross products have magnitude below $2^{61}$. The three products in the translated determinant sum to less than $2^{124}$ in absolute value. The baseline widens those products to signed 128 bits.

Scanning all current boxes at each insertion costs $\Theta(n^2)$ time and the mesh uses $O(n)$ storage. The divide-and-conquer algorithm in [Guibas and Stolfi, §9, Figure 23](https://www.wias-berlin.de/people/si/course/files/GuibasStolfi85-QuadEdge.pdf#page=41) instead merges adjacent triangulations in linear time per level, giving $O(n\log n)$ total time with the same exact predicates. The public Harbor smoke oracle runs the baseline.
