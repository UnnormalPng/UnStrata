/* Boot script, loaded as a classic script by index.html in the same order these blocks
   used to sit inline. They are separate files now because the window carries a strict
   Content-Security-Policy that allows no inline script at all. */
// A first visit that landed on #/setup goes to Chat instead. The hash is the router's own state;
// ./src/native.js answers only the routes it builds, and `#/setup` is not one of them.
(() => {
  const wrong = /^#\/(setup|onboarding)(\/|$)/;
  if (wrong.test(location.hash)) location.replace(location.pathname + location.search + '#/chat');
})();
