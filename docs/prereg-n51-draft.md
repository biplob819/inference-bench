# Draft: the N5.1 prereg amendment

Not in force. This is the amendment N5.1 adds to docs/prereg.md once the owner answers OD-1 to OD-11 (specs/N5.1-quality-next-to-speed/spec.md). Every slot is OWNER TO SET. docs/prereg.md is unchanged until then, so the prereg N3.1 and N4.1 pin keeps its bytes (as D-9.7 and D-15.1). The amendment's number is the next free one when it is written.

## Amendment 4: the N5.1 quality check

Written and committed before any N5.1 measured run. Each slot is the owner's answer to the OD it names (specs/N5.1-quality-next-to-speed/spec.md), as src/ibench/evals/n51.yaml `owner:` says, written by `ibench quality prereg`. `ibench quality run` refuses a measured run unless this file, hashed through this amendment, is the plan's prereg_sha256 and every slot below is exactly the plan's. The base threshold above is unchanged: 4-bit is labelled acceptable only if its EvalKit score is within 2 points (0-100 EvalKit score) of FP16. Results are published pass or fail.

- **Task and eval set**: OWNER TO SET (OD-1)
- **Questions**: OWNER TO SET (OD-2)
- **Score**: OWNER TO SET (OD-3)
- **Configurations**: OWNER TO SET (OD-4)
- **Engine**: OWNER TO SET (OD-4)
- **Decoding**: OWNER TO SET (OD-5)
- **Two-point rule**: OWNER TO SET (OD-6)
- **8-bit**: OWNER TO SET (OD-7)
- **Unjudged**: OWNER TO SET (OD-8)
- **Passes**: OWNER TO SET (OD-9)
- **Re-run rule**: OWNER TO SET (OD-10)
- **Kaggle hours**: OWNER TO SET (OD-11)
