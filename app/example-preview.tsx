'use client';

import { useState } from 'react';
import { ArrowUpRight, BookOpen, Briefcase, Calendar, Image, Sparkles } from 'lucide-react';
import Link from 'next/link';

const examples = [
  { label: 'Everyday', icon: Calendar, question: 'Help me plan a relaxed Saturday with friends.', reply: 'Start with a late brunch, pick one thing to do nearby, and leave the evening open. Here’s a plan you can share.', steps: ['11:00 · Brunch somewhere walkable', '1:00 · Browse a market or take a park walk'] },
  { label: 'Learn', icon: BookOpen, question: 'Explain compound interest like I’m new to it.', reply: 'Think of a snowball rolling downhill. Each layer picks up more snow, just like your interest can earn interest of its own.', steps: ['Year 1 · $100 earns $5 at 5%', 'Year 2 · Your new $105 earns $5.25'] },
  { label: 'Work', icon: Briefcase, question: 'Turn these meeting notes into a follow-up.', reply: 'Here’s a short update you can send. It puts the decision first and gives everyone a clear next step.', steps: ['Decision · Start with a small pilot', 'Next step · Share the draft by Friday'] },
  { label: 'Create', icon: Image, question: 'Give me a visual direction for a café poster.', reply: 'Try a deep orange headline on cream paper, with a single oversized coffee cup and a little grain for texture.', steps: ['Palette · Burnt orange, cream, espresso', 'Layout · One headline, one image, one detail'] },
];

export default function ExamplePreview() {
  const [active, setActive] = useState(0);
  const example = examples[active];

  return (
    <section className="site-preview" id="examples" aria-label="Explore example conversations">
      <div className="site-preview-inner">
        <div className="site-preview-top">
          <span><Sparkles size={17} aria-hidden="true" /> A conversation with ChatOTL</span>
          <span className="site-preview-label">Example</span>
        </div>
        <div className="site-example-picker" role="group" aria-label="Example topics">
          {examples.map(({ label, icon: Icon }, index) => (
            <button key={label} type="button" aria-pressed={active === index} onClick={() => setActive(index)}>
              <Icon size={15} aria-hidden="true" /> {label}
            </button>
          ))}
        </div>
        <div className="site-preview-message" aria-live="polite" aria-atomic="true">
          <p className="site-preview-prompt">{example.question}</p>
          <div className="site-preview-answer">
            <Sparkles size={18} aria-hidden="true" />
            <div>
              <p>{example.reply}</p>
              <ul>{example.steps.map((step) => <li key={step}>{step}</li>)}</ul>
            </div>
          </div>
        </div>
        <Link href="/chat" className="site-preview-link">Start your own chat <ArrowUpRight size={16} aria-hidden="true" /></Link>
      </div>
    </section>
  );
}
