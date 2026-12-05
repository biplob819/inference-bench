# Changelog

<!-- One entry per node, tagged with the node id: the records gate looks for [<node>]. -->

## [W0.1] Repository and harness

- Build Harness installed: graph, catalog, gates, specs, decisions and lessons.
- 2026-12-05: PRD, Tech Spec, build graph seeded from the Tech Spec milestones, prereg template, Apache-2.0 licence and project docs.
- 2026-12-05: Prereg thresholds set by the owner: 3-run spread within 5%, held-out cost prediction within 15%, 4-bit acceptable within 2 points of FP16.
- 2026-12-05: Tests for the harness self-tests, the pre-push hook, a clean secret scan and CI running ruff and pytest.
- 2026-12-05: Verifier found four weak tests; all fixed and proven by breaking the guarded thing (L-2). W0.1 green.
