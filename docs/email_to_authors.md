> **Nota para o Gabriel (PT).** Envie este e-mail só depois de (1) tornar o repositório público e (2) escolher a licença
> (e checar a compatibilidade com o código MAPLE deles, que não tem arquivo de licença na nossa cópia).
> Troque `<REPO URL>` pelo link real. Os e-mails abaixo vêm do PDF do artigo (arXiv v1, 2023); confira se ainda valem.

---

**To:** Erik Carlsson <ecarlsson@math.ucdavis.edu>, John Carlsson <jcarlsso@usc.edu>
**Subject:** Reimplementation and Lean formalization of your dual active set alpha complex

Dear Professors Carlsson,

I am a mathematics student and researcher at UFMG (Belo Horizonte, Brazil), and I would like to thank you for
"Computing the alpha complex using dual active set quadratic programming". Computing alpha complexes without the
Delaunay triangulation is what made it possible for me to study the topology of TabPFN v2 representations,
where the ambient dimension is far too large for Delaunay-based tools.

While doing that work I wrote a GPU (PyTorch) reimplementation of your method, with a float32 screen whose
verdicts are confirmed in float64 or exact rational arithmetic, and an incremental version that carries the
complex across a sequence of point clouds. I also formalized, in Lean 4, the soundness of the decision procedure
(KKT certificates for acceptance, weak duality for rejection). Everything is described in the README:

    <REPO URL>

I should say clearly that the method is entirely yours. I also ran your MAPLE reference code, unmodified, on
the same inputs as my implementation (the setup is in the repository's benchmark/ folder). In a few near-tie
cases, the reference implementation omits a handful of simplices that my exact decider accepts with a checked
certificate (for instance, an edge whose squared length is 3.99999213 at r = 1). Could this be an effect of the
active-set tolerances? I would be glad to share these inputs, and I would welcome any feedback, corrections or
suggestions.

Two small questions: is there a citation you would prefer besides the arXiv paper, and how would you like your
reference code to be acknowledged or licensed if I mention it in the repository?

With many thanks and best regards,
Gabriel Ribeiro
Universidade Federal de Minas Gerais (UFMG), Belo Horizonte, Brazil
