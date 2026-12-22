import type { Metadata } from 'next';
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { PublicHeader, PublicFooter } from '../site-chrome';
import { getSiteUrl } from '@/lib/site-url';
import { latestFoundationExperiment, modelEvidence, productionDisclosure, researchBranch, researchDate, researchDescription, researchMetrics, researchModels, researchSources } from '@/lib/model-research';

export const metadata: Metadata = {
  title: 'Independent Language Model Research | ChatOTL',
  description: researchDescription,
  alternates: { canonical: '/research' },
  openGraph: { title: 'ChatOTL — Independent Language Model Research', description: researchDescription, url: '/research', type: 'website', siteName: 'ChatOTL' },
  twitter: { card: 'summary', title: 'ChatOTL — Independent AI research', description: researchDescription },
};

export default function ResearchPage() {
  const url = getSiteUrl() + '/research';
  const structuredData = { '@context': 'https://schema.org', '@type': 'WebPage', name: 'ChatOTL independent language model research', url, description: researchDescription, dateModified: researchDate, publisher: { '@type': 'Organization', name: 'ChatOTL', url: getSiteUrl() } };
  return (
    <div className="site-paper">
      <a className="site-skip" href="#main-content">Skip to content</a>
      <PublicHeader />
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(structuredData).replace(/</g, '\\u003c') }} />
      <main id="main-content" className="site-wrap site-research-main">
        <header className="site-research-intro">
          <p className="site-research-kicker">ChatOTL Research · Updated <time dateTime={researchDate}>December 21, 2026</time></p>
          <h1>Technology and research</h1>
          <p>ChatOTL builds its own application, workspace features and AI infrastructure. We also independently design, train and evaluate our experimental language model, OTL Nano. This technical page documents that work.</p>
          <p className="site-research-disclosure">{productionDisclosure}</p>
          <div className="site-research-links"><a href={researchBranch} className="site-button site-quiet">Research source <ArrowRight size={17} aria-hidden="true" /></a><Link href="/" prefetch={false} className="site-button site-quiet">Back to ChatOTL</Link></div>
        </header>
        <dl className="site-research-stats" aria-label="Verified research milestones">
          <div className="site-research-stat"><dt>Qualified corpus tokens</dt><dd>1.397B<span className="site-research-stat-detail">{researchMetrics.documents.toLocaleString('en-US')} documents; distinct from training exposures.</span></dd></div>
          <div className="site-research-stat"><dt>Best ordinary-wide perplexity</dt><dd>{researchModels[0].perplexity.toFixed(4)}<span className="site-research-stat-detail">Fixed TinyStories unseen panel; lower is better.</span></dd></div>
          <div className="site-research-stat"><dt>Foundation47 recovered causal updates</dt><dd>36,000<span className="site-research-stat-detail">27,647,814 target exposures across two continuations.</span></dd></div>
        </dl>
        <section className="site-research-section" aria-labelledby="latest-experiment-heading">
          <h2 id="latest-experiment-heading">Latest experiment: Foundation103</h2>
          <p className="site-research-copy">
            Completed December 21, 2026 · {latestFoundationExperiment.trainingUpdates.toLocaleString('en-US')} training updates · {latestFoundationExperiment.positions.toLocaleString('en-US')} token positions.
          </p>
          <p className="site-research-copy">
            {latestFoundationExperiment.outcome} The public model cards below remain unchanged because the experiment did not qualify a new checkpoint for promotion.
          </p>
          <div className="site-research-links">
            <a href={latestFoundationExperiment.evidence}>Independent audit evidence</a>
            <a href="https://github.com/jonnyt123/ChatOTL/actions/runs/50738333045">Training and audit workflow</a>
          </div>
        </section>
        <section className="site-research-section" aria-labelledby="models-heading">
          <h2 id="models-heading">OTL Nano architecture cards</h2>
          <p className="site-research-copy">Experimental variants of OTL Nano, not separate commercial products. Perplexity is measured on the same fixed evaluation panel; the regression and stored INT8 numbers use a separate regression panel. All four checkpoints passed interrupted-recovery checks. No broad assistant or production qualification is claimed.</p>
          <div className="site-research-models">
            {researchModels.map(model => <article id={model.id} className="site-research-model" key={model.id}>
              <p className="site-research-kicker">Experimental · retained</p>
              <h3>{model.name}</h3><p>{model.architecture}</p>
              <dl><dt>Selected update step</dt><dd>{model.step.toLocaleString('en-US')}</dd><dt>Parent unseen PPL</dt><dd>{model.parent.toFixed(6)}</dd><dt>Unseen PPL</dt><dd>{model.perplexity.toFixed(6)}</dd><dt>Regression PPL (FP32)</dt><dd>{model.regression.toFixed(6)}</dd><dt>Regression PPL (stored INT8)</dt><dd>{model.int8Regression.toFixed(6)}</dd></dl>
              <p>{model.limitation}</p><a href={modelEvidence(model)}>Checkpoint, weights and benchmark evidence</a>
            </article>)}
          </div>
        </section>
        <section className="site-research-section" aria-labelledby="capabilities-heading">
          <h2 id="capabilities-heading">Beyond language prediction</h2>
          <ul>
            <li><strong>Model integrity:</strong> independent Foundation47 audit verified two retained checkpoints, 248 FP32 tensors, 332 stored INT8 tensors and 248 optimizer states. <a href={researchSources.audit}>Audit evidence</a>.</li>
            <li><strong>Numerical execution:</strong> native dynamic INT8 reproduced 400/400 learned local transitions and 3,051/3,051 newly generated compound cases. This is a constrained arithmetic executor, not general mathematical reasoning. <a href={researchSources.native}>Qualification evidence</a>.</li>
            <li><strong>Identifier extraction:</strong> explicit task routing achieved 687/1,024 new authored synthetic tests (690/1,024 stored INT8). Task identity is supplied by the caller; general language routing is unqualified. <a href={researchSources.extraction}>Extraction benchmark</a>.</li>
            <li><strong>Corpus provenance:</strong> the retained TinyStories training corpus contains 1,396,737,385 extended-tokenizer tokens. A further 2,769,504 tokens from 15 human-authored editions remain quarantined; none are admitted. <a href={researchSources.corpusTraining}>Corpus manifest</a> · <a href={researchSources.corpus}>Quarantine reconciliation</a>.</li>
          </ul>
        </section>
        <section className="site-research-section" aria-labelledby="limitations-heading">
          <h2 id="limitations-heading">What the results do—and do not—mean</h2>
          <p className="site-research-copy">Our current models are compact research models, not alternatives to frontier assistants. TinyStories perplexity measures prediction on a narrow narrative domain, not factual accuracy or general intelligence. Independent narrative testing showed a small consistency regression even as perplexity improved. External human-authored editions remain much harder, and full historical corpus clearance is incomplete. Long-context retrieval, general instruction following and arithmetic language interpretation remain unqualified.</p>
          <p className="site-research-copy">We keep stronger checkpoints, reject regressions, publish evaluation evidence and preserve the distinction between experimental models and live product features. <a href={researchSources.narrative}>Read the narrative comparison</a>.</p>
        </section>
        <section className="site-research-section" aria-labelledby="docs-heading">
          <h2 id="docs-heading">Reproducibility and documentation</h2>
          <p className="site-research-copy">Explore the actual training implementations, checkpoint manifests, model cards, evaluation methods and limitations. The research snapshots are pinned to immutable Git commits rather than estimates of future training results.</p>
          <div className="site-research-links"><a href="https://github.com/jonnyt123/ChatOTL/blob/main/docs/model-research.md">Research overview and methodology</a><a href="https://github.com/jonnyt123/ChatOTL/blob/main/docs/model-cards.md">Detailed model cards</a><a href={researchBranch}>Research source</a><a href="https://github.com/jonnyt123/ChatOTL/blob/714958cd094c972d5db63e3d8f5c2cab6fa161da/research/otl-ai/NANO_V1_COMPLETION.md">Nano v1.0 completion criteria</a></div>
        </section>
      </main>
      <PublicFooter />
    </div>
  );
}
