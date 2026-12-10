import assert from 'node:assert/strict';
import test from 'node:test';
import { replyBlocks, replyInline, safeReplyLink } from '../lib/chat/reply-markdown.ts';

test('reply Markdown retains plain text, exact JSON and file citations', () => {
  for (const text of ['A saved fixture reply.', '{"name":"Book Swap Sunday"}', 'The file says so. [file:fixture.txt chunk:1]']) {
    assert.deepEqual(replyBlocks(text), [{type:'paragraph',text}]);
    assert.deepEqual(replyInline(text), [{type:'text',text}]);
  }
});
test('headings, lists, quotes and fenced code preserve order and whitespace', () => {
  assert.deepEqual(replyBlocks('# Guide\n\n- first\n- second\n\n3. third\n4. fourth\n\n> note\n> line\n\n~~~js\n  const x = 1;\n\n~~~\nDone'), [
    {type:'heading',level:1,text:'Guide'}, {type:'list',ordered:false,start:1,items:['first','second']},
    {type:'list',ordered:true,start:3,items:['third','fourth']}, {type:'quote',text:'note\nline'},
    {type:'code',language:'js',text:'  const x = 1;\n'}, {type:'paragraph',text:'Done'},
  ]);
  assert.deepEqual(replyBlocks('\x60\x60\x60ts\n  const x ='), [{type:'code',language:'ts',text:'  const x ='}]);
  assert.deepEqual(replyBlocks('\x60\x60\x60\x60\n\x60\x60\x60\n\x60\x60\x60\x60'), [{type:'code',language:'',text:'\x60\x60\x60'}]);
});
test('inline formatting and HTTP links are parsed but executable or misleading URLs stay literal', () => {
  assert.deepEqual(replyInline('**bold** *italic* \x60code\x60 [docs](https://example.com/a)'), [
    {type:'strong',text:'bold'},{type:'text',text:' '},{type:'emphasis',text:'italic'},{type:'text',text:' '},{type:'code',text:'code'},{type:'text',text:' '},{type:'link',text:'docs',href:'https://example.com/a'},
  ]);
  for (const url of ['javascript:alert(1)','data:text/html,x','//evil.example','https://trusted.example@evil.example','https://a.example\\evil','https://a.example/\t','file:///etc/passwd']) assert.equal(safeReplyLink(url),null);
  const raw = '<img src=x onerror=alert(1)> [bad](javascript:evil) **unfinished';
  assert.equal(replyInline(raw).map(t=>t.text).join(''),raw);
  assert.equal(replyInline('![pixel](https://example.com/pixel)').some(t=>t.type==='link'),false);
});
test('oversized and unfinished replies remain available without truncation', () => {
  const text = '# '+ 'x'.repeat(64001);
  assert.deepEqual(replyBlocks(text), [{type:'paragraph',text}]);
  assert.deepEqual(replyInline('**unfinished'), [{type:'text',text:'**unfinished'}]);
});

test('pipe tables support alignment, escaped pipes and following paragraphs', () => {
  const source = '| Item | Qty | Note |\n| :--- | ---: | :---: |\n| **A** | 2 | x\\|y |\n| B | 3 | <script> |\n\nAfter';
  assert.deepEqual(replyBlocks(source), [
    {type:'table',headers:['Item','Qty','Note'],alignment:['left','right','center'],rows:[['**A**','2','x|y'],['B','3','<script>']]},
    {type:'paragraph',text:'After'},
  ]);
});
test('invalid or unfinished tables keep original text and fenced tables stay code', () => {
  for (const source of ['| A | B |\n| --- |','| A | B |\n| --- | --- |','| A | B |\n| --- | --- |\n| extra | cell | here |']) {
    assert.deepEqual(replyBlocks(source), [{type:'paragraph',text:source}]);
  }
  const body = '| A | B |\n| --- | --- |\n| x | y |';
  assert.deepEqual(replyBlocks('~~~md\n'+body+'\n~~~'), [{type:'code',language:'md',text:body}]);
  assert.deepEqual(replyBlocks(body+'\n| malformed |'), [{type:'table',headers:['A','B'],alignment:[null,null],rows:[['x','y']]},{type:'paragraph',text:'| malformed |'}]);
});
