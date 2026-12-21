import assert from 'node:assert/strict';
import test from 'node:test';
import {composerLengthState,composerCharacterLimit} from '../lib/chat/composer-limits.ts';
test('composer limits match text, image and team provider routes',()=>{
  assert.equal(composerCharacterLimit('chat'),200000);
  assert.equal(composerCharacterLimit('web'),200000);
  assert.equal(composerCharacterLimit('image'),4000);
  assert.equal(composerCharacterLimit('team'),4000);
  assert.deepEqual(composerLengthState('  '+ 'x'.repeat(4000)+'  ','image'),{count:4000,limit:4000,over:false,near:true});
  assert.equal(composerLengthState('x'.repeat(4001),'team').over,true);
  assert.equal(composerLengthState('x'.repeat(200001),'chat').over,true);
  assert.equal(composerLengthState('short','chat').near,false);
});
