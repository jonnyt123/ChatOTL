import assert from 'node:assert/strict';
import test from 'node:test';
import { readWorkspaceCompletionContent, requestedRetryDelay, RetryableWorkspaceError, runFailureUpdate, WorkspaceProviderError, LEGACY_WORKSPACE_FAILURE, canRetryFailedWorkspaceRun, workspaceFailureDiagnostic, WorkspaceSearchError, isWorkspaceSearchFailure, workspaceRetryGuidance } from '../lib/workspaces/run-state.ts';

const now = Date.parse('2026-12-04T00:00:00Z');

test('temporary workspace failures schedule bounded backoff and honor provider wait', () => {
  const run = { attempts: 2, max_steps: 3 };
  assert.deepEqual(runFailureUpdate(run, new RetryableWorkspaceError(), now), {
    state: 'queued', last_error: null, retry_at: '2026-12-04T00:02:00.000Z',
  });
  assert.equal(runFailureUpdate(run, new RetryableWorkspaceError(180_000), now).retry_at, '2026-12-04T00:03:00.000Z');
});

test('saved planning, drafting and review turns do not increase the retry delay', () => {
  const run = {
    attempts: 8,
    max_steps: 14,
    planning: ['interpret', 'suggest', 'propose', 'agree'].map((phase) => ({ phase })),
    steps: [
      { agentReview: { status: 'changes_requested' } },
      { agentReview: { status: 'pending' } },
    ],
  };
  assert.equal(runFailureUpdate(run, new RetryableWorkspaceError(), now).retry_at, '2026-12-04T00:01:00.000Z');
  assert.equal(runFailureUpdate({ ...run, attempts: 9 }, new RetryableWorkspaceError(), now).retry_at, '2026-12-04T00:02:00.000Z');
});

test('automatic backoff stays within fifteen minutes and honors longer provider delays', () => {
  const run = { attempts: 13, max_steps: 14 };
  assert.equal(runFailureUpdate(run, new RetryableWorkspaceError(), now).retry_at, '2026-12-04T00:15:00.000Z');
  assert.equal(runFailureUpdate(run, new RetryableWorkspaceError(1_800_000), now).retry_at, '2026-12-04T00:30:00.000Z');
});

test('retry-after supports delay seconds and HTTP dates', () => {
  assert.equal(requestedRetryDelay('90', now), 90_000);
  assert.equal(requestedRetryDelay('Fri, 04 Dec 2026 00:01:30 GMT', now), 90_000);
  assert.equal(requestedRetryDelay('1000000', now), 86_400_000);
  for (const value of [null, 'garbage', 'Thu, 03 Dec 2026 23:59:59 GMT']) {
    assert.equal(requestedRetryDelay(value, now), 0);
  }
});

test('nonretryable errors and exhausted attempts never return to the queue', () => {
  assert.equal(runFailureUpdate({ attempts: 1, max_steps: 3 }, new Error('invalid'), now).state, 'failed');
  const result = runFailureUpdate({ attempts: 3, max_steps: 3 }, new RetryableWorkspaceError(), now);
  assert.equal(result.state, 'limit');
  assert.equal(result.retry_at, null);
});

test('truncated, blank and interrupted provider responses retry without saving partial content', () => {
  const completion = (finish_reason, content, refusal) => ({ choices: [{ finish_reason, message: { content, refusal } }] });
  assert.equal(readWorkspaceCompletionContent(completion('stop', '{"ok":true}')), '{"ok":true}');
  for (const payload of [
    null, {}, { choices: [] }, completion('length', '{"partial":'),
    completion('stop', '   '), completion('stop', null),
    completion('insufficient_system_resource', ''), completion('aborted', ''),
  ]) assert.throws(() => readWorkspaceCompletionContent(payload), RetryableWorkspaceError);
  for (const payload of [completion('content_filter', ''), completion('stop', '', 'Declined'), completion('tool_calls', '')]) {
    assert.throws(() => readWorkspaceCompletionContent(payload), error => error instanceof Error && !(error instanceof RetryableWorkspaceError));
  }
});

test('failed run recovery preserves the budget and excludes explicit refusals and blocked plans', () => {
  const run = { state: 'failed', attempts: 5, max_steps: 14, last_error: LEGACY_WORKSPACE_FAILURE, planning: [], steps: [] };
  assert.equal(canRetryFailedWorkspaceRun(run), true);
  for (const patch of [{ attempts: 14 }, { state: 'ended' }, { last_error: 'The provider declined this workspace turn.' }, { planning: [{status:'blocked'}] }, { steps:[{agentReview:{status:'blocked'}}] }]) {
    assert.equal(canRetryFailedWorkspaceRun({...run, ...patch}), false);
  }
  const failure = runFailureUpdate(run, new WorkspaceProviderError('http', 402), now);
  assert.deepEqual(workspaceFailureDiagnostic(failure.last_error), {code:'WORKSPACE_PROVIDER_HTTP',status:402});
  assert.equal(canRetryFailedWorkspaceRun({...run,...failure}), false);
  assert.equal(workspaceFailureDiagnostic(runFailureUpdate(run,new WorkspaceProviderError('declined'),now).last_error).code,'WORKSPACE_PROVIDER_DECLINED');
});

test('search failure is distinguishable and eligible for explicit recovery without exposing upstream details', () => {
  const run = {state:'failed', attempts:5, max_steps:14, planning:[], steps:[]};
  for (const [kind,code] of [['quota','WORKSPACE_SEARCH_QUOTA'],['unavailable','WORKSPACE_SEARCH_UNAVAILABLE'],['request','WORKSPACE_SEARCH_FAILED']]) {
    const failure = runFailureUpdate(run,new WorkspaceSearchError(kind),now);
    assert.equal(failure.state,'failed');
    assert.equal(failure.retry_at,null);
    assert.equal(workspaceFailureDiagnostic(failure.last_error).code,code);
    assert.equal(isWorkspaceSearchFailure(failure.last_error),true);
    assert.equal(canRetryFailedWorkspaceRun({...run,...failure}),true);
  }
  assert.equal(isWorkspaceSearchFailure('private upstream data'),false);
});

test('safe transient reasons survive queued and exhausted attempts and guide only valid output recovery', () => {
  const run = {attempts:5,max_steps:14,planning:[{},{},{},{}],steps:[]};
  for (const [reason, code] of [['truncated','WORKSPACE_PROVIDER_TRUNCATED'],['empty','WORKSPACE_PROVIDER_EMPTY'],['invalid','WORKSPACE_PROVIDER_INVALID_RESPONSE'],['files','WORKSPACE_PROVIDER_INVALID_FILES'],['interrupted','WORKSPACE_PROVIDER_INTERRUPTED'],['timeout','WORKSPACE_PROVIDER_TIMEOUT'],['network','WORKSPACE_PROVIDER_NETWORK']]) {
    const failure = runFailureUpdate(run,new RetryableWorkspaceError(0,reason),now);
    assert.equal(failure.state,'queued');
    assert.equal(workspaceFailureDiagnostic(failure.last_error).code,code);
    assert.equal(runFailureUpdate({...run,attempts:14},new RetryableWorkspaceError(0,reason),now).last_error,failure.last_error);
    assert.equal(workspaceRetryGuidance(failure.last_error).length,['truncated','empty','invalid','files'].includes(reason)?1:0);
  }
  const limit = runFailureUpdate(run,new RetryableWorkspaceError(180000,'http',429),now);
  assert.deepEqual(workspaceFailureDiagnostic(limit.last_error),{code:'WORKSPACE_PROVIDER_RATE_LIMIT',status:429});
  assert.equal(limit.retry_at,'2026-12-04T00:03:00.000Z');
  const transient = runFailureUpdate(run,new RetryableWorkspaceError(0,'http',503),now);
  assert.deepEqual(workspaceFailureDiagnostic(transient.last_error),{code:'WORKSPACE_PROVIDER_TRANSIENT_HTTP',status:503});
  assert.deepEqual(workspaceRetryGuidance('untrusted provider response'),[]);
  assert.equal(workspaceFailureDiagnostic(runFailureUpdate(run,new DOMException('secret details','TimeoutError'),now).last_error).code,'WORKSPACE_PROVIDER_TIMEOUT');
});
