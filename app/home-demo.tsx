'use client';

import dynamic from 'next/dynamic';
import { useState } from 'react';
import { ChevronDown } from 'lucide-react';

const ExamplePreview = dynamic(() => import('./example-preview'), {
  ssr: false,
  loading: () => <p role="status" className="site-demo-loading">Loading example…</p>,
});

export default function HomeDemo() {
  const [opened, setOpened] = useState(false);
  return (
    <details className="site-home-demo" id="examples" onToggle={event => {
      if (event.currentTarget.open) setOpened(true);
    }}>
      <summary>See an example <ChevronDown size={16} aria-hidden="true" /></summary>
      {opened && <ExamplePreview />}
    </details>
  );
}
