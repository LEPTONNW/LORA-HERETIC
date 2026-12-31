// SPDX-License-Identifier: AGPL-3.0-or-later
// Internal IDs stay stable for existing session state. Keys are display positions.
export const ANALYSIS=7
export const tabs=[0,ANALYSIS,1,2,3,4,5,6]
export const labels=['overview','analysis','history','logs','settings','quantTab','serveTab','bankTab']
export function adjacent(tab,back){
  return tabs[(tabs.indexOf(tab)+(back?-1:1)+tabs.length)%tabs.length]
}
