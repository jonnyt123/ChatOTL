import assert from 'node:assert/strict';
import test from 'node:test';
import { createDirectionPrompt, ideaDirectionsFromMetadata, ideaDirectionsPrompt, nextIdeaDirectionsPrompt, parseIdeaDirections, readIdeaDirections, readNextIdeaDirections, selectedIdeaTitles, splitIdeaDirections } from '../lib/chat/idea-directions.ts';

const directions = [
  { title: 'Plot planner', instruction: 'Create a garden layout planner.' },
  { title: 'Harvest exchange', instruction: 'Create a neighbor-to-neighbor produce exchange.' },
  { title: 'Beginner coach', instruction: 'Create a guided planting course.' },
];
const { marker, prompt } = ideaDirectionsPrompt('test');

test('show exactly three bounded and distinct creation directions', () => {
  assert.deepEqual(ideaDirectionsFromMetadata({ idea_directions: directions }), directions);
  assert.deepEqual(readIdeaDirections(directions.slice(0, 2)), []);
  assert.deepEqual(readIdeaDirections([...directions, directions[0]]), []);
  assert.deepEqual(readIdeaDirections([directions[0], directions[1], { ...directions[2], title: ' PLOT  PLANNER ' }]), []);
  assert.deepEqual(readIdeaDirections([directions[0], directions[1], { ...directions[2], instruction: 'x'.repeat(301) }]), []);
  assert.equal(createDirectionPrompt(directions[0]), 'Create the “Plot planner” version. Create a garden layout planner.');
});

test('stream the reply while keeping direction markers and JSON out of it', () => {
  assert.ok(prompt.endsWith(marker));
  assert.ok(prompt.includes('The requested output takes priority over these optional directions.'));
  assert.ok(prompt.includes('asks for a strict format'));
  const body = 'Here are directions for a community garden app.';
  const wire = body + marker + JSON.stringify(directions);
  for (let cut = 0; cut <= wire.length; cut++) {
    const splitter = splitIdeaDirections(marker);
    const streamed = splitter.push(wire.slice(0, cut)) + splitter.push(wire.slice(cut));
    const result = splitter.finish();
    assert.equal(streamed + result.tail, body);
    assert.deepEqual(result.directions, directions);
  }
});

test('invalid or absent directions preserve the ordinary reply', () => {
  const normal = splitIdeaDirections(marker);
  assert.equal(normal.push('An ordinary answer.') + normal.finish().tail, 'An ordinary answer.');
  assert.deepEqual(normal.finish().directions, []);

  const invalid = splitIdeaDirections(marker);
  assert.equal(invalid.push('Keep this answer.' + marker + 'invalid JSON'), 'Keep this answer.');
  assert.deepEqual(invalid.finish(), { tail: '', directions: [] });

  const fenced = splitIdeaDirections(marker);
  assert.equal(fenced.push('Keep this answer.' + marker + '\x60\x60\x60json\n' + JSON.stringify(directions) + '\n\x60\x60\x60'), 'Keep this answer.');
  assert.deepEqual(fenced.finish().directions, directions);
});

test('turning idea buttons off passes reply text through without parsing a footer', () => {
  const splitter = splitIdeaDirections(null);
  const text = 'Example marker:' + marker + JSON.stringify(directions);
  assert.equal(splitter.push(text.slice(0, 24)) + splitter.push(text.slice(24)), text);
  assert.deepEqual(splitter.finish(), { tail: '', directions: [] });
});

test('a selected direction calls for a finished result and three new ways to develop it', () => {
  const previous = ['Starter exchange', 'Garden directory', 'Plot map'];
  const selected = selectedIdeaTitles({ previous_idea_titles: previous });
  assert.deepEqual(selected, previous);
  assert.equal(selectedIdeaTitles({ previous_idea_titles: [true, ...previous.slice(1)] }), undefined);
  const { prompt: followup } = ideaDirectionsPrompt('selected', previous);
  assert.ok(followup.includes('Complete the selected work in the visible reply first.'));
  assert.ok(followup.includes(JSON.stringify(previous)));
  assert.ok(nextIdeaDirectionsPrompt(previous).includes('Return an empty array if the reply declines the request'));
  assert.deepEqual(readNextIdeaDirections(parseIdeaDirections(JSON.stringify(directions)), previous), directions);
  assert.deepEqual(readNextIdeaDirections(directions, ['  PLOT   PLANNER  ']), []);
});
