# hayashiyus.github.io

Reviewed static research blog, published with GitHub Pages from `main` at `/`.

- [Books / 講義ノート](https://hayashiyus.github.io/books/) · [算術的テンソル幾何とファインマン図（PDF）](https://hayashiyus.github.io/books/atg-feynman.pdf)
- [All articles / 記事一覧](https://hayashiyus.github.io/blog/)
- [The answer was already in hand — English](https://hayashiyus.github.io/blog/hugging-face-incident/en/) · [日本語版](https://hayashiyus.github.io/blog/hugging-face-incident/ja/)
- [Dialogue rewrites the reward — English](https://hayashiyus.github.io/blog/dialogue-rewrites-the-reward/en/) · [日本語版](https://hayashiyus.github.io/blog/dialogue-rewrites-the-reward/ja/)
- [What Did the Model Preserve? — English research proposal](https://hayashiyus.github.io/blog/codebook-ontology/en/)
- [English article](https://hayashiyus.github.io/blog/weight-space-geometry/en/)
- [日本語版](https://hayashiyus.github.io/blog/weight-space-geometry/ja/)
- [Source archive and reproduction materials](blog/weight-space-geometry/en/downloads/research-feature.zip)

The archive contains the editable article sources, build scripts, selected media,
measurement aggregates, model revisions and reproduction instructions. Its README
distinguishes completed probes, mathematical examples and unperformed experiments.
Model weights and benchmark data are obtained separately. The E5 file is a planning
snapshot, not a runnable experiment package. Third-party material retains its own
licenses and attribution; see the archive and article for provenance.

Only current reviewed English and Japanese builds are staged here. Local review
pages, connection scripts, credentials and server-specific information are excluded.
`publication.json` records hashes of the reviewed manuscripts and figure manifests.

## Codebook / ontology article

`blog/codebook-ontology/en/` contains the reviewed 12 November 2026 English article, watercolor animation, figures, local KaTeX runtime/fonts, source Markdown, and finite/algebra verification scripts. The VAE theorem, separate finite construction, and proposed (unperformed) open-weight LLM experiments are distinguished throughout. `blog/codebook-ontology/publication.json` records release hashes.

## Reward articles (Japanese originals with English editions)

`blog/dialogue-rewrites-the-reward/` and `blog/hugging-face-incident/` each hold a Japanese original (`ja/`) and its English edition (`en/`), dated 24 November 2026 and published here on 25 November 2026. Each language folder is self-contained: the page, its stylesheets, the script for the interactive figures, the local KaTeX stylesheet and fonts, and the cover media. `dialogue-rewrites-the-reward/*/research/claude-numbers.json` is the numerical record cited in that article. The pages are staged from the source builds by a script that changes only the language switch, the links between the two articles, and the links to material not published here (earlier versions, supplements, bundled drafts), which are removed and marked "(未公開)" / "(unpublished)". `blog/<slug>/publication.json` records the source build hashes and the file hashes.

## Blog URLs and future articles

`/blog/` is the article index. Publish new articles below `/blog/<article-slug>/<language>/` and add their links and original publication dates to `blog/index.html` and `sitemap.xml`. Existing article URLs are permanent, including the English and Japanese WSP links already shared on X. Adding an article to the index does not change its URL, publication date, or content.

This repository maintains the site-wide index, homepage, sitemap, and README. When copying a new article build from a separate source project, update only that article's subtree; do not replace these shared files with a single-article staging build.
