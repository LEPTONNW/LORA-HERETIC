const require_toString = require("../util/toString.js");
// src/compat/string/capitalize.ts
/**
* Converts the first character of string to upper case and the remaining to lower case.
*
* @param string - The string to capitalize.
* @returns The capitalized string.
*
* @example
* const convertedStr1 = capitalize('fred') // returns 'Fred'
* const convertedStr2 = capitalize('FRED') // returns 'Fred'
* const convertedStr3 = capitalize('') // returns ''
*/
function capitalize(str) {
	const lowercased = require_toString.toString(str).toLowerCase();
	const characters = Array.from(lowercased);
	return characters.length === 0 ? "" : characters[0].toUpperCase() + characters.slice(1).join("");
}
exports.capitalize = capitalize;
