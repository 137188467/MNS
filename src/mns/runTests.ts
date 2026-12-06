import { runMnsAutomatedTests } from './testSuite';

const results = runMnsAutomatedTests();

console.log('\n=== MNS 0.6 Automated Test Suite ===\n');
let failedCount = 0;

for (const test of results) {
  const status = test.passed ? 'PASS' : 'FAIL';
  if (!test.passed) failedCount += 1;
  console.log(`[${status}] ${test.name} (${test.durationMs} ms)`);
  console.log(`       Expected: ${test.expected}`);
  console.log(`       Actual:   ${test.actual}`);
  console.log(`       Detail:   ${test.detail}\n`);
}

console.log(`Summary: ${results.length - failedCount}/${results.length} tests passed.`);

if (failedCount > 0) {
  process.exit(1);
}
