# Release boundaries

The [MIT License](LICENSE) applies to original NoteRank software. This source release does not license third-party material or grant rights to redistribute research inputs or learned artifacts.

## Trained parameters included for research

The [primary scoring model](noterank/model) contains two files derived from IAM handwriting samples. We provide them for noncommercial research and reproducibility. The MIT license covers the original software only. IAM describes noncommercial research use of its database and requests registration and citation. Its published terms do not explicitly discuss redistribution of trained parameters. This release makes no claim of IAM endorsement or permission for commercial use. Review the [provider’s terms](https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database) for your intended use.

## Material outside this release

Keep the following outside public Git history, release assets, pull requests, test logs and issue attachments pending rights review.

- IAM source images, identifiers, line archives and per-writer features.
- Other trained weights, frozen reference vectors, per-search tables and matrices derived from research inputs.
- Case documents, annotated scans, crops and embedded reports containing reproductions or identifying information.
- Original bundled archives, model caches and generated data exports.

Visitor submissions, feedback records, credentials and operational data are outside the research package.

IAM provides data for noncommercial research and requests registration and citation. Consult the [provider’s terms and acquisition instructions](https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database). Cite U. Marti and H. Bunke, The IAM-database: An English Sentence Database for Off-line Handwriting Recognition, International Journal on Document Analysis and Recognition 5, 39–46 (2002).

The historical material comes from archival reproductions, including National Enquirer material archived by A Candy Rose and a public note PDF. A public URL alone does not document permission to relicense the files. Record the applicable rights, permitted scope, required attribution and any privacy review before releasing individual artifacts.

The supplement itself supplies no license. The two parameter files above were selected separately for this release. Confirm provenance for any third-party contributions. Deterministic pseudonyms can be linked back to inputs. Keep even pseudonymous mappings, score ledgers, per-query predictions, pooled descriptors and earlier derived tables under review. A matching hash establishes file identity only.

The private supplement preserves dependency notices in metadata/notices. This release bundles no wheels or third-party runtimes. Review the actual versions and bundled components when packaging dependencies. See the [IAM paper](https://doi.org/10.1007/s100320200071) and [Fiel and Sablatnig on local features for writer retrieval](https://cvl.tuwien.ac.at/wp-content/uploads/2014/12/fiel-das121.pdf).
