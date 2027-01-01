# Publishing a release

For the maintainer. The tag `v0.1.0` exists only locally until these steps are done.

## Before pushing the tag

- [ ] **Decide who the citation names.** [CITATION.cff](../CITATION.cff) and the BibTeX entry in the
      [README](../README.md#citation) name "LoRAscope contributors", like the [LICENSE](../LICENSE). To name a
      person instead, replace the line `- name: …` under `authors`:

      ```yaml
      authors:
        - family-names: "<family name>"
          given-names: "<given name>"
          affiliation: "<optional>"
          orcid: "https://orcid.org/<optional>"
      ```

- [ ] **Check the release date** in `CITATION.cff` and [CHANGELOG.md](../CHANGELOG.md).
- [ ] **Merge the branch `docs/release`** with a merge commit, not by squashing. Otherwise the tagged commit is not part of
      `main`, and neither is the commit that the demo's run names.
- [ ] **If anything changed after tagging,** move the tag:
      `git tag -f -a v0.1.0 -m "LoRAscope v0.1.0: initial public release"`

## Publish

- [ ] For a DOI, first sign in to [Zenodo](https://zenodo.org/) with GitHub and switch the repository on there. Zenodo only
      archives releases that are made afterwards, and reads `CITATION.cff`.
- [ ] `git push origin main --tags`
- [ ] Create the GitHub release from the tag, with the text of the changelog:
      `gh release create v0.1.0 --verify-tag --title "LoRAscope v0.1.0" --notes-file <file>`
- [ ] Add the DOI to `CITATION.cff` and the README, for the next release.

Do not attach weights, SavedModels, adapters, recordings or Docker images to the release. SavedModels contain the weights,
which are CC BY-NC 4.0.
