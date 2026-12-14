"""Front end of the core language: source positions, lexer, syntax tree and parser."""

from .lexer import KEYWORDS, Tok, lex
from .nodes import *  # noqa: F403  re-exported for the resolver, checker and code generator
from .nodes import __all__ as _nodes
from .parser import Parser, parse
from .source import FILE_STRIDE, FILES, SyntaxErr, where

__all__ = ["FILE_STRIDE", "FILES", "KEYWORDS", "Parser", "SyntaxErr", "Tok", "lex", "parse", "where", *_nodes]
