"""安全的数学表达式计算器工具。"""

from __future__ import annotations

import ast
import logging
import math
import operator
from typing import Any

logger = logging.getLogger(__name__)

SAFE_OPERATORS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

SAFE_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}
SAFE_NAMES = {"pi": math.pi, "e": math.e}


class Calculator:
    """Evaluate numeric expressions without calling Python's eval()."""

    def __init__(
        self,
        max_depth: int = 20,
        max_expression_length: int = 1000,
        max_power_exponent: int = 10_000,
    ) -> None:
        self.max_depth = max_depth
        self.max_expression_length = max_expression_length
        self.max_power_exponent = max_power_exponent

    def evaluate(self, expression: str) -> str:
        expression = expression.strip()
        if not expression:
            return "错误: 表达式不能为空"
        if len(expression) > self.max_expression_length:
            return "错误: 表达式过长"

        try:
            tree = ast.parse(expression, mode="eval")
            self._validate(tree, depth=0)
            result = self._evaluate_node(tree.body, depth=0)
            if isinstance(result, bool) or not isinstance(result, (int, float)):
                raise ValueError("结果不是数字")
            if isinstance(result, float):
                if not math.isfinite(result):
                    return "错误: 结果无效 (无穷大或非数字)"
                return f"{result:.6f}".rstrip("0").rstrip(".")
            return str(result)
        except SyntaxError as exc:
            return f"语法错误: {exc.msg}"
        except (ArithmeticError, TypeError, ValueError, RecursionError) as exc:
            return f"计算错误: {exc}"

    def _validate(self, node: ast.AST, depth: int) -> None:
        if depth > self.max_depth:
            raise RecursionError("表达式深度超过限制")

        allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Call)
        if not isinstance(node, allowed):
            raise ValueError(f"不允许的节点类型: {type(node).__name__}")

        if isinstance(node, ast.Constant) and (
            isinstance(node.value, bool) or not isinstance(node.value, (int, float))
        ):
            raise ValueError("只允许数字常量")
        if isinstance(node, ast.Name) and node.id not in SAFE_NAMES | set(SAFE_FUNCTIONS):
            raise ValueError(f"不允许的名称: {node.id}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_FUNCTIONS:
                raise ValueError("只允许调用安全数学函数")
            if node.keywords and any(keyword.arg is None for keyword in node.keywords):
                raise ValueError("不允许展开函数参数")
        if isinstance(node, ast.BinOp):
            if type(node.op) not in SAFE_OPERATORS:
                raise ValueError(f"不允许的运算符: {type(node.op).__name__}")
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
                if abs(node.right.value) > self.max_power_exponent:
                    raise ValueError("指数超过限制")

        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.operator, ast.unaryop, ast.expr_context)):
                continue
            self._validate(child, depth + 1)

    def _evaluate_node(self, node: ast.AST, depth: int) -> int | float:
        if depth > self.max_depth:
            raise RecursionError("表达式深度超过限制")
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in SAFE_NAMES:
                return SAFE_NAMES[node.id]
            return SAFE_FUNCTIONS[node.id]
        if isinstance(node, ast.UnaryOp):
            operation = SAFE_OPERATORS[type(node.op)]
            return operation(self._evaluate_node(node.operand, depth + 1))
        if isinstance(node, ast.BinOp):
            operation = SAFE_OPERATORS[type(node.op)]
            left = self._evaluate_node(node.left, depth + 1)
            right = self._evaluate_node(node.right, depth + 1)
            return operation(left, right)
        if isinstance(node, ast.Call):
            function = SAFE_FUNCTIONS[node.func.id]
            args = [self._evaluate_node(arg, depth + 1) for arg in node.args]
            kwargs = {
                keyword.arg: self._evaluate_node(keyword.value, depth + 1)
                for keyword in node.keywords
            }
            return function(*args, **kwargs)
        raise ValueError(f"不允许的节点类型: {type(node).__name__}")

    def __repr__(self) -> str:
        return f"Calculator(max_depth={self.max_depth})"


def calculator_tool(expression: str) -> str:
    """计算数学表达式并返回格式化结果。"""
    return Calculator().evaluate(expression)
