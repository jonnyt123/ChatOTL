'use client';

import { useId } from 'react';
import { ArrowUpRight } from 'lucide-react';
import type { IdeaDirection } from '@/lib/chat/idea-directions';

export default function IdeaDirectionButtons({ directions, focusId, heading = 'Choose a direction', description, disabled, onChoose }: {
  directions: IdeaDirection[];
  focusId?: string;
  heading?: string;
  description?: string;
  disabled?: boolean;
  onChoose: (direction: IdeaDirection, index: number) => void;
}) {
  const id = useId();
  if (directions.length !== 3) return null;
  return (
    <section id={focusId} tabIndex={focusId ? -1 : undefined} aria-labelledby={id}
      className="mt-4 scroll-mt-5 border-t border-white/10 pt-3 focus-visible:outline-2 focus-visible:outline-teal-200">
      <h4 id={id} className="text-sm font-semibold text-slate-100">{heading}</h4>
      {description && <p className="mt-1 text-xs text-slate-400">{description}</p>}
      <div className="mt-2 grid gap-2">
        {directions.map((direction, index) => (
          <button key={direction.title} type="button" disabled={disabled} onClick={() => onChoose(direction, index)}
            aria-label={`Create ${direction.title}`} aria-describedby={`${id}-${index}`}
            className="flex min-w-0 items-start gap-2 rounded-xl border border-teal-300/20 bg-teal-300/5 px-3 py-2 text-left hover:bg-teal-300/10 focus-visible:outline-2 focus-visible:outline-teal-300 disabled:opacity-50">
            <ArrowUpRight size={16} className="mt-0.5 shrink-0 text-teal-200" aria-hidden="true" />
            <span className="min-w-0">
              <span className="block break-words text-sm font-medium text-teal-100">Create {direction.title}</span>
              <span id={`${id}-${index}`} className="block break-words text-xs text-slate-300">{direction.instruction}</span>
            </span>
          </button>
        ))}
      </div>
    </section>
  );
}
