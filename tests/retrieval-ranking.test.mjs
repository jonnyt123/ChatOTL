import assert from 'node:assert/strict';
import test from 'node:test';
import { boundFileExcerpts, RETRIEVAL_EXCERPT_CHARACTERS, rankFileChunks, RETRIEVAL_CANDIDATES, RETRIEVAL_LIMIT } from '../lib/files/retrieval-ranking.ts';
const row = (document_id, chunk_index, content) => ({ document_id, chunk_index, content });

test('ranks coverage and rare terms above repeated generic terms', () => {
  const rows = [row('a', 0, 'invoice invoice invoice'), row('a', 1, 'invoice shipping 429'), row('b', 0, 'shipping invoice'), row('b', 1, 'invoice')];
  assert.equal(rankFileChunks(rows, 'What is invoice shipping 429?', ['a', 'b'])[0], rows[1]);
  assert.equal(rankFileChunks(rows, 'invoice shipping 429', ['a', 'b'])[1], rows[2]);
  assert.equal(rows[0].chunk_index, 0);
});

test('uses whole Unicode tokens and normalizes compatibility forms', () => {
  const rows = [row('a', 0, 'carton 123'), row('b', 0, 'ART １２３ café')];
  assert.equal(rankFileChunks(rows, 'art 123 CAFÉ', ['a','b'])[0], rows[1]);
});

test('fallback covers each requested document before taking its next chunk', () => {
  const rows = [row('a', 2, 'x'), row('a', 0, 'x'), row('b', 3, 'y'), row('a', 1, 'x'), row('b', 0, 'y')];
  assert.deepEqual(rankFileChunks(rows, 'what is it', ['b','a'], 4).map(r => [r.document_id,r.chunk_index]), [['b',0],['a',0],['b',3],['a',1]]);
});

test('filters unauthorized and duplicate rows, preserves deterministic ties and bounds context', () => {
  const rows = [row('other',0,'target'), ...Array.from({length: 48}, (_,i)=>row('a',47-i,'target')), row('a',0,'target')];
  const result = rankFileChunks(rows,'target',['a']);
  assert.equal(RETRIEVAL_CANDIDATES,48);
  assert.equal(result.length,RETRIEVAL_LIMIT);
  assert.deepEqual(result.map(r=>r.chunk_index),Array.from({length:10},(_,i)=>i));
  assert.deepEqual(rankFileChunks([], 'target', ['a']),[]);
});

test('ranked RPC excerpts enforce ownership, unique chunks, character budget and surrogate boundaries', () => {
  const long = 'x'.repeat(1799) + '😀' + 'secret tail';
  const rows = [row('foreign',0,'foreign'), row('a',-1,'invalid'), row('a',8,long), row('a',8,'duplicate'), row('b',0,'valid'), ...Array.from({length:20},(_,i)=>row('a',i+20,'x'.repeat(9000)))];
  const bounded = boundFileExcerpts(rows,['a','b']);
  assert.equal(bounded.length,10);
  assert.equal(bounded[0].chunk_index,8);
  assert.equal(bounded[0].content.length,1799);
  assert.equal(bounded[1].document_id,'b');
  assert.ok(bounded.every(r=>r.content.length<=RETRIEVAL_EXCERPT_CHARACTERS));
  assert.ok(bounded.reduce((n,r)=>n+r.content.length,0)<=18000);
  assert.equal(rows[2].content,long);
  assert.deepEqual(boundFileExcerpts([row('a',0,'  ')],['a']),[]);
});
