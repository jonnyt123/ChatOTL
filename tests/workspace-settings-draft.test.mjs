import test from 'node:test';
import assert from 'node:assert/strict';
import {workspaceDraftChanged} from '../lib/workspaces/settings-draft.ts';
const saved={title:'A',goal:'B',completion_criteria:'C',requiredFiles:'README.md',status:'in_progress',web_search_enabled:false,run_web_search_default:false,run_files_default:false};
test('workspace draft guard detects every changed field, not object identity',()=>{
  assert.equal(workspaceDraftChanged({...saved},saved),false);
  for(const [key,value] of Object.entries(saved)){
    assert.equal(workspaceDraftChanged({...saved,[key]:typeof value==='boolean'?!value:value+' changed'},saved),true,key);
  }
  assert.equal(workspaceDraftChanged({...saved},saved),false);
});
