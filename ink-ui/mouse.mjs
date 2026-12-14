// SPDX-License-Identifier: AGPL-3.0-or-later

// Ink consumes unrecognized control sequences before useInput. Observe the
// same stdin data without reading from the stream or changing keyboard input.
export function mouseDecoder(onPress,onWheel=()=>{}) {
  let pending='', pasting=false
  return chunk=>{
    const text=pending+String(chunk)
    pending=''
    for (const match of text.matchAll(/\x1b\[(200~|201~|<(0|64|65);(\d+);(\d+)M)/g)) {
      if (match[1]==='200~') pasting=true
      else if (match[1]==='201~') pasting=false
      else if (!pasting) {
        if (match[2]==='0') onPress(Number(match[3]),Number(match[4]))
        else onWheel(match[2]==='64'?-1:1)
      }
    }
    // Retain only an incomplete mouse or paste delimiter across reads.
    const last=text.lastIndexOf('\x1b')
    if (last>=0 && text.length-last<32) {
      const tail=text.slice(last)
      if (/^\x1b(?:\[(?:20[01]?|2|<[0-9;]*)?)?$/.test(tail)) pending=tail
    }
  }
}

export function watchMouse(onPress,onWheel) {
  const receive=mouseDecoder(onPress,onWheel)
  process.stdin.on('data',receive)
  process.stdout.write('\x1b[?1006h\x1b[?1000h')
  function stop() {
    process.off('exit',stop)
    process.stdin.off('data',receive)
    process.stdout.write('\x1b[?1000l\x1b[?1006l')
  }
  process.once('exit',stop)
  return stop
}
