## Plan
- Bring #35 up to date with main and review it fully before the user opens it on cram2 main; keep the PR's design.

## Done
- Merged main (krrood split into krrood-* distributions, failures.py -> exceptions.py, NamingRegistry -> code_generation.naming, IsSubClassOrRole(super_classes=)); 4d8a251bf7.
- Local review: report in axioms_wt/.claude/claude_reviews; all must-fix items (F1-F15) fixed with failing-first tests; 9a58ea8a4f pushed; description updated.

## Next
- Optional review items O1-O10 (deferred by the user).
- Bring #36 and #37 up to date: classifying_class, ClassifiedByAxiom with axiom(cls, *, candidate), URIRef import in the generated module.
- The user opens the cram2 PR (label new-feature).
