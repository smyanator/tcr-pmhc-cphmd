# Preprint submission guide

Written 30 December 2026, while the LiveCoMS presubmission letter is with the
section editor. The journal says editors reply in about two weeks and that
submissions without an approved letter are rejected without review, so the
preprint exists to put a dated, citable version on the record in the meantime.

LiveCoMS permits this. Its author information says that because authors keep
full copyright, "they may make any other archival copies they wish to, or
deposit a copy in any institutional or other repository." Posting a preprint
does not spend the journal submission.

## Where to post: ChemRxiv, Theoretical and Computational Chemistry

Constant-pH molecular dynamics is computational chemistry, and ChemRxiv's
readers overlap with the people LiveCoMS serves, which is who would actually
use this protocol. Posting is free and the submitting author needs an ORCID iD,
which you have.

### Read this first: the platform changed this year

ChemRxiv moved off Cambridge Open Engage onto Wiley's Research Exchange
Preprints in January 2026. Submissions were halted around 14 January and the
new site launched about a week later. The migration itself is finished.

That matters because most guidance about ChemRxiv online still describes the
old platform. **I could not verify the current rules.** chemrxiv.org refuses
automated access, and I will not work around a bot check, so everything in the
table below comes from secondary sources or from pages written before the move.
It will load normally in your own browser.

**Check these three things on the site before you start, which takes about two
minutes and you have to visit it anyway:**

1. That new submissions are open.
2. The current subject category list, and that Theoretical and Computational
   Chemistry is still one of them.
3. The licence options on the submission form.

If anything contradicts this guide, the site wins. Support is
support@chemrxiv.org.

### Why not bioRxiv

You ruled it out from experience with the Sindbis paper, and its own published
rules back that up rather than contradict it. bioRxiv's list of content it does
not post includes "theses/undergraduate dissertations, term papers" and
"teaching/instructive materials," and it says a computational paper must be a
full research article because "molecular modeling" on its own is generally not
sufficient. A screener who reads a student-authored protocol paper against that
list has several grounds to decline it.

ChemRxiv's documented screening criteria are narrower: curators who are PhD
chemists check for plagiarism, and for offensive, dangerous or non-scientific
content. There is no student-work or article-type exclusion in them.

### Why not arXiv

Closed to you as of 21 January 2026. A new submitter now needs both an
institutional email address and previous authorship on an accepted paper in the
same endorsement domain, or a personal endorsement from an established arXiv
author. You have neither, so arXiv means finding an endorser first, which is
slower than waiting for the editor.

### If ChemRxiv declines or is closed

**Preprints.org** next: free, issues a DOI, indexed, broad scope, light
screening. **Zenodo** is the floor: it posts anything and issues a DOI, with no
screening and no readership. Use Zenodo only to secure a date if both others
fail.

One preprint, one DOI. Do not post to two servers at once.

## Before you submit

Items 1 and 2 are blocking.

- [ ] **1. Make the GitHub repository public.** The preprint cites
      `https://github.com/smyanator/tcr-pmhc-cphmd` for the code, figure data
      and simulation inputs. While it is private every reader hits a 404 and the
      data-availability statement is false. LiveCoMS requires it independently:
      its author information says the manuscript must be prepared "in a suitable
      public GitHub repository." Command:

      gh repo edit smyanator/tcr-pmhc-cphmd --visibility public --accept-visibility-change-consequences

- [ ] **2. Get Jinto's agreement in writing.** You confirm on the form that
      every co-author approved posting. An email or message saying yes is
      enough; keep it.

- [ ] **3. Check your ORCID is on your ChemRxiv account.** The submitting
      author needs one. Yours is 0009-0001-6068-7540. Jinto does not need one
      to be listed as a co-author, though the journal will ask later.

- [ ] **4. Read the AI-use declaration once more.** It is in the manuscript in
      your wording and states that the authors drafted, reviewed and revised all
      text, arguments, interpretations and conclusions. A preprint makes that
      statement permanent, public and citable under a DOI, which a private
      repository did not.

- [ ] **5. Rebuild the PDF** so the posted file matches the repository:

      cd paper && tectonic -X compile tcr-pmhc-cphmd.tex

      Expect 8 pages, no undefined references, both figures as vector art.

## Filling in the form

| Field | What to enter |
|---|---|
| Title | A constant-pH molecular dynamics protocol for resolving per-site protonation change at a T cell receptor-peptide-MHC interface. **Drop the `[Article v0.1]` suffix** the manuscript carries: that bracket marks a LiveCoMS article type and means nothing here |
| Authors | Smyan Reddy (submitting and corresponding), Jinto Fong |
| Affiliation | Lambert High School, Suwanee, Georgia, USA |
| Corresponding email | mathlete.world@gmail.com |
| ORCID | 0009-0001-6068-7540 |
| Category | Theoretical and Computational Chemistry. Physical Chemistry is the second choice if that one has gone |
| Content type | Working paper, meaning new research results. Not a review |
| Abstract | Paste from `abstract_plaintext.txt` in this folder. The LaTeX maths is already converted: 0.366 +/- 0.061 and 1.4 sigma. Put the real symbols back if the form accepts them |
| Licence | **CC BY 4.0.** ChemRxiv also offers CC BY-NC and CC BY-NC-ND, and a restrictive one may be preselected. Pick CC BY deliberately: the repository is CC BY 4.0 and LiveCoMS publishes under CC BY 4.0, so anything narrower contradicts both |
| Funding | None. Say so plainly rather than leaving it blank |
| Competing interests | None |
| File | One PDF with all text, tables and figures: `paper/tcr-pmhc-cphmd.pdf` |

On compute, credit personal machines, free-tier cloud GPUs and rented cloud GPU
time bought on personal accounts. Do not write an institutional
high-performance computing credit.

Screening ran about two to three business days on the old platform. Treat that
as a guide, not a promise, until you see the current figure.

## After it posts

1. Add the DOI to the repository README and to the manuscript's
   data-availability section, then amend and force-push so the history stays at
   one commit.
2. Tell the LiveCoMS section editor in the existing thread that a preprint is
   posted, and give the DOI. It shows the work is real and dated.
3. Add the DOI wherever the project is listed for competitions.

## What not to do

- Do not post once a journal has accepted the paper. A preprint server takes a
  manuscript up to publication, never after.
- Do not submit to a journal through any "submit to journal" button on the
  preprint server. LiveCoMS will not be on that list, and the route would
  bypass the presubmission letter it requires.

## Where these rules came from

Checked on 30 December 2026.

Read directly, so reliable:

- LiveCoMS information for authors: the presubmission letter requirement, the
  public GitHub repository requirement, CC BY 4.0, and the statement that
  authors may deposit a copy in any other repository.
  https://livecomsjournal.org/index.php/livecoms/information/authors
- bioRxiv FAQ: the list of content types it does not post, and the requirement
  that a computational paper be a full research article.
  https://www.biorxiv.org/about/FAQ

Secondary or possibly stale, because chemrxiv.org refuses automated access:

- ChemRxiv licence options (CC BY 4.0, CC BY-NC 4.0, CC BY-NC-ND 4.0), the
  Theoretical and Computational Chemistry category, the ORCID requirement for
  the submitting author, screening by PhD chemists, and the two-to-three
  business day screening time. These describe the platform as it was before the
  January 2026 migration.
  https://chemrxiv.org/submission-guide and https://chemrxiv.org/faqs
- The migration to Wiley's Research Exchange Preprints.
  https://www.chemistryviews.org/chemrxiv-joins-wileys-research-exchange-preprints-platform/
  and https://www.atypon.com/news/chemrxiv-migration-to-research-exchange-preprints-what-we-learned-in-nine-months
- arXiv endorsement policy and the January 2026 change.
  https://info.arxiv.org/help/endorsement.html and
  https://blog.arxiv.org/category/arxiv-updates

Not established either way: whether ChemRxiv requires an institutional
affiliation. Nothing found says it does. If the form rejects a school
affiliation, that is the point to fall back to Preprints.org.
