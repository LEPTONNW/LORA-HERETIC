// src/compat/function/debounce.ts
function debounce(func, debounceMs = 0, options = {}) {
	if (typeof options !== "object") options = {};
	const { leading = false, trailing = true } = options;
	const wait = Number(debounceMs) || 0;
	const maxWait = "maxWait" in options ? Math.max(Number(options.maxWait) || 0, wait) : null;
	let pendingThis = void 0;
	let pendingArgs = null;
	let result = void 0;
	let timeoutId = null;
	let lastCallAt = null;
	let lastInvokeAt = 0;
	const invoke = () => {
		const thisArg = pendingThis;
		const args = pendingArgs;
		pendingThis = void 0;
		pendingArgs = null;
		lastInvokeAt = Date.now();
		result = func.apply(thisArg, args);
	};
	const isInvokeDue = (now) => lastCallAt === null || now - lastCallAt >= wait || maxWait !== null && now - lastInvokeAt >= maxWait;
	const schedule = (ms) => {
		timeoutId = setTimeout(onTimerEnd, Math.min(ms, 2147483647));
	};
	const onTimerEnd = () => {
		const now = Date.now();
		if (isInvokeDue(now)) {
			flush();
			return;
		}
		const untilWait = wait - (now - lastCallAt);
		schedule(maxWait === null ? untilWait : Math.min(untilWait, maxWait - (now - lastInvokeAt)));
	};
	const cancel = () => {
		if (timeoutId !== null) {
			clearTimeout(timeoutId);
			timeoutId = null;
		}
		pendingThis = void 0;
		pendingArgs = null;
		lastCallAt = null;
		lastInvokeAt = 0;
	};
	const flush = () => {
		if (timeoutId === null) return result;
		timeoutId = null;
		if (trailing && pendingArgs !== null) invoke();
		else {
			pendingThis = void 0;
			pendingArgs = null;
		}
		return result;
	};
	const debounced = function(...args) {
		const now = Date.now();
		const isDue = isInvokeDue(now);
		pendingThis = this;
		pendingArgs = args;
		lastCallAt = now;
		if (isDue && timeoutId === null) {
			lastInvokeAt = now;
			schedule(wait);
			if (leading) invoke();
		} else if (isDue && maxWait !== null) {
			clearTimeout(timeoutId);
			schedule(wait);
			invoke();
		} else if (timeoutId === null) schedule(wait);
		return result;
	};
	debounced.cancel = cancel;
	debounced.flush = flush;
	return debounced;
}
exports.debounce = debounce;
