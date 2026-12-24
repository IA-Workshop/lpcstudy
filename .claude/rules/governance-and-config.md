---
paths:
  - "docs/agent/governance/**"
  - ".claude/**"
---

# Governance and agent configuration

- **Agent configuration** (`.claude/`, `DEVELOPMENT_WORKFLOW.md`) changes through a pull request that the owner merges. Say plainly what a change removes or loosens, and what covers it now.
- **Governance files** stay as the record of the rules under which the sealed results were made. Do not edit them. The README in that folder says which parts apply now.
- **The ledger** is append-only. Use `tools/ledger.py append`, only for a statement that the owner approved, and quote the approving words. Entries are for freezes, seed commitments, promotions and rulings on sealed results.
