# ERI-Bench private release checklist

Candidate distribution: eri-reliability-research 0.8.0 (existing package version).
Release status: private candidate only. No DOI or public publication.

## Metadata awaiting approval
- Proposed software title: ERI-Bench: Explanation Reliability Index Benchmark.
- Proposed software license: BSD-3-Clause, subject to institutional and contributor approval. This proposal is NOT a license grant.
- Author and contributor list, ORCID identifiers, affiliations, corresponding contact and author order: confirm explicitly with contributors before creating public CITATION.cff or Zenodo metadata.
- Link the accepted or submitted manuscript only when authorized and use the appropriate persistent identifier.
- Use the actual tagged commit and release date; never invent a DOI.

## Private release artifacts
Build wheel and sdist, execute clean-install tests and tutorials, include software-only source archive, README, release checklist and SHA256SUMS. Archive must exclude manuscript sources, experimental data, credentials and Git history. Retain exact commit SHA. A private CI artifact is not a Zenodo deposit and has retention limits.

## Independent usability evaluation
Ask a researcher uninvolved in implementation to install the wheel in a fresh environment, run the examples without developer help, perform one real-model evaluation, interpret coverage/undefined/clipping, and report setup time, errors, ambiguities and reproducibility. Record OS/Python versions, exact wheel digest, commands, outcomes and issues. Do not label a clean CI installation an independent human evaluation.

## Public release gates
1. All tests and notebooks executed successfully on the candidate SHA.
2. Clean package metadata checks.
3. Approved authorship, license and institutional release permission.
4. Independent usability report, issues triaged.
5. Review archive for confidential content and third-party license obligations.
6. Authorize public repository/package/Zenodo publication explicitly.
