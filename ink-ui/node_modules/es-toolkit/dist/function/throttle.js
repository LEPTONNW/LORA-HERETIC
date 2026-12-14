// src/function/throttle.ts
/**
* Creates a throttled function that only invokes the provided function at most once
* per every `throttleMs` milliseconds.
*
* If you keep calling it, the first call runs right away, and after that the function runs at a steady
* pace of once every `throttleMs` milliseconds, with the arguments of the most recent call. When you stop
* calling, the last call isn't dropped. It runs within `throttleMs` milliseconds.
*
* @template F - The type of function.
* @param func - The function to throttle.
* @param throttleMs - The number of milliseconds to throttle executions to.
* @returns A new throttled function that accepts the same parameters as the original function.
*
* @example
* const throttledFunction = throttle(() => {
*   console.log('Function executed');
* }, 1000);
*
* // Will log 'Function executed' immediately
* throttledFunction();
*
* // Will log 'Function executed' after 1 second
* throttledFunction();
*/
function throttle(func, throttleMs, { signal, edges = ["leading", "trailing"] } = {}) {
	const leading = edges.includes("leading");
	const trailing = edges.includes("trailing");
	let pendingThis = void 0;
	let pendingArgs = null;
	let timeoutId = null;
	const openWindow = () => {
		if (timeoutId !== null) clearTimeout(timeoutId);
		timeoutId = setTimeout(onWindowEnd, throttleMs);
	};
	const invoke = (thisArg, args) => {
		openWindow();
		func.apply(thisArg, args);
	};
	const flush = () => {
		if (pendingArgs === null) return;
		const thisArg = pendingThis;
		const args = pendingArgs;
		pendingThis = void 0;
		pendingArgs = null;
		invoke(thisArg, args);
	};
	const onWindowEnd = () => {
		timeoutId = null;
		flush();
	};
	const cancel = () => {
		if (timeoutId !== null) {
			clearTimeout(timeoutId);
			timeoutId = null;
		}
		pendingThis = void 0;
		pendingArgs = null;
	};
	const throttled = function(...args) {
		if (signal?.aborted) return;
		if (timeoutId === null) {
			if (leading) {
				invoke(this, args);
				return;
			}
			openWindow();
		}
		if (trailing) {
			pendingThis = this;
			pendingArgs = args;
		}
	};
	throttled.cancel = cancel;
	throttled.flush = flush;
	signal?.addEventListener("abort", cancel, { once: true });
	return throttled;
}
exports.throttle = throttle;
