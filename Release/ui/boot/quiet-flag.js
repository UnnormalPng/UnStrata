/* Boot script, loaded as a classic script by index.html in the same order these blocks
   used to sit inline. They are separate files now because the window carries a strict
   Content-Security-Policy that allows no inline script at all. */
/* `data-unstrata-quiet` is kept: ./src/*.js reads it to decide whether a transport failure paints
   a plate or stays quiet, and that choice belongs to this layer, not to a hidden banner. */
document.documentElement.dataset.unstrataQuiet = 'on';
