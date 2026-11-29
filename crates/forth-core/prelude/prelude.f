( forthfry standard prelude.

  Everything beyond the core primitives is written in Forth itself.
  The control-flow layer is defined with the compiler words 0BRANCH,
  BRANCH, >RESOLVE, <RESOLVE, HERE and POSTPONE, and executed at
  compile time through the IMMEDIATE mechanism, exactly the way a
  user would define new syntax.

  Stack comments use the form  before -- after  with the top of
  stack on the right. )

( ---- control flow ---- )

: IF      POSTPONE 0BRANCH, ; IMMEDIATE
: ELSE    POSTPONE BRANCH, SWAP POSTPONE >RESOLVE ; IMMEDIATE
: THEN    POSTPONE >RESOLVE ; IMMEDIATE
: BEGIN   POSTPONE HERE ; IMMEDIATE
: UNTIL   POSTPONE 0BRANCH, SWAP POSTPONE <RESOLVE ; IMMEDIATE
: WHILE   POSTPONE 0BRANCH, ; IMMEDIATE
: REPEAT  POSTPONE BRANCH, ROT POSTPONE <RESOLVE POSTPONE >RESOLVE ; IMMEDIATE

( DO ... LOOP: the loop parameters live on the return stack for the whole
  loop, so the setup and step code is inlined with POSTPONE rather than
  called — a helper word would return with the parameters sitting on top
  of its own return frame. )

: DO      POSTPONE SWAP POSTPONE >R POSTPONE >R POSTPONE HERE ; IMMEDIATE
: LOOP
    POSTPONE R> POSTPONE 1 POSTPONE + POSTPONE DUP POSTPONE R@ POSTPONE =
    POSTPONE 0= POSTPONE 0BRANCH,
    POSTPONE >R POSTPONE BRANCH, ROT POSTPONE <RESOLVE POSTPONE >RESOLVE
    POSTPONE DROP POSTPONE R> POSTPONE DROP ; IMMEDIATE

( ---- stack shuffles ---- )

: NIP    ( a b -- b )         SWAP DROP ;
: TUCK   ( a b -- b a b )     SWAP OVER ;
: 2DUP   ( a b -- a b a b )   OVER OVER ;
: 2DROP  ( a b -- )           DROP DROP ;
: ?DUP   ( a -- a a | a )     DUP IF DUP THEN ;

( ---- comparisons and logic ---- )

: <>      ( a b -- f )   = 0= ;
: <=      ( a b -- f )   > 0= ;
: >=      ( a b -- f )   < 0= ;
: 0<      ( n -- f )     0 < ;
: 0>      ( n -- f )     0 > ;
: INVERT  ( n -- ~n )    -1 XOR ;
: NEGATE  ( n -- -n )    0 SWAP - ;
: TRUE    ( -- -1 )      -1 ;
: FALSE   ( -- 0 )       0 ;

( ---- arithmetic ---- )

: ABS     ( n -- |n| )     DUP 0< IF NEGATE THEN ;
: MIN     ( a b -- min )  2DUP < IF DROP ELSE NIP THEN ;
: MAX     ( a b -- max )  2DUP > IF DROP ELSE NIP THEN ;
: 1+      ( n -- n+1 )    1 + ;
: 1-      ( n -- n-1 )    1 - ;
: 2*      ( n -- n*2 )    2 * ;
: 2/      ( n -- n/2 )    2 / ;
: CELLS   ( n -- bytes )  8 * ;
: CELL+   ( addr -- +8 )  8 + ;
: +!      ( x addr -- )   DUP @ ROT + SWAP ! ;

( ---- output ---- )

: (U.DIGITS) ( u -- )  DUP 10 < IF 48 + EMIT ELSE DUP 10 / RECURSE 10 MOD 48 + EMIT THEN ;
: TYPE   ( addr len -- )  0 DO DUP C@ EMIT 1 + LOOP DROP ;
: (.)    ( n -- )
  DUP -9223372036854775808 = IF
    45 EMIT S" 9223372036854775808" TYPE
  ELSE
    DUP 0< IF 45 EMIT 0 SWAP - THEN
    (U.DIGITS)
  THEN ;
: .      ( n -- )   (.) 32 EMIT ;
: SPACE  ( -- )     32 EMIT ;
: CR     ( -- )     10 EMIT ;
: U.     ( n -- )   (U.DIGITS) 32 EMIT ;

( I must be inlined: a helper word would push its own return frame on top
  of the loop index. Same reason DO/LOOP inlines its step code above. )

: I POSTPONE R@ ; IMMEDIATE
