Fonts for the documentation site
================================

The typefaces of the documentation, served from this directory so that the site
does not depend on a third-party font host. They are declared in
docs/stylesheets/extra.css. Each font is distributed under its own licence, in
the files named below, and not under this project's Apache-2.0 licence.

MgOpenCosmetica{Regular,Oblique,Bold,BoldOblique}.ttf
    Headings and navigation. MgOpen Cosmetica 1.00, an Optima clone by Magenta
    Ltd. (2004). It stands in for the URW Classico of ddimmery.com, whose
    licence allows only non-commercial distribution.
    Licence: the MgOpen licence, LICENCE-MgOpen.txt (also embedded in each
    font). It permits use, copying and redistribution, and allows a modified
    font to be distributed only under a name without "MgOpen". The files are
    therefore the upstream TrueType fonts byte for byte, neither subset nor
    recompressed to WOFF2.
    Source: MgOpen-20050515.tar.gz, the release of 15 May 2005, as kept in
    Fedora's source cache for its mgopen-fonts package
    (md5 9ad4bba3d173e92734320286bfff4c8e). SHA-256 of the files:
      5c1b488e9229eefeba3e1d9e73d04d381cce560f2a2f22144bfc6c514fc4a7f4  MgOpenCosmeticaRegular.ttf
      17b1f602769e1811d9e2164b5fce9258b640c2379c3a0779324840a041ee7eff  MgOpenCosmeticaOblique.ttf
      bd39ae914721142b2304a3c197edfeee081d044a955233430f3604becafd72e2  MgOpenCosmeticaBold.ttf
      efc981b08b91fa8eff8f791a8d7d9a5a83809c45a5bf57e94e085ce6258d1904  MgOpenCosmeticaBoldOblique.ttf
    The fonts cover Basic Latin, Greek and part of Latin-1, and carry no
    kerning table. Characters they lack (arrows, the en dash) come from the
    fallback fonts.

Domitian-{Roman,Italic,Bold,BoldItalic}.woff2
    Body text. Domitian, a Palatino clone by Daniel Benjamin Miller built on
    URW's Palladio.
    Licence: upstream offers a choice of the GNU Affero GPL 3 with a font
    exception, the LaTeX Project Public License 1.3c, or the SIL Open Font
    License 1.1 (COPYING at https://ctan.org/pkg/domitian). Redistributed here
    under the Open Font License, OFL-Domitian.txt. No reserved font name is
    declared.
    Source: copied unmodified from https://github.com/ddimmery/web
    (src/assets/fonts, commit 80416870f1b34202b00bc949b137e03951d8dca2).

MonaspaceArgon-Variable.woff2
    Code. Monaspace Argon 1.101 by GitHub Next, variable in weight, width and
    slant.
    Licence: SIL Open Font License 1.1, OFL-MonaspaceArgon.txt, with the
    reserved font name "Monaspace".
    Source: copied unmodified from https://github.com/ddimmery/web (same
    commit); upstream is https://github.com/githubnext/monaspace.
