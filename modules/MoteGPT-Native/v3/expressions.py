"""Optional arithmetic and list-expression checker. Never executes Python source."""
import ast
import operator

class Unsupported(ValueError):pass

def bound(x):
    if type(x)==int and abs(x)<=10**12:return x
    if type(x)==str and len(x)<=256 and x.isprintable():return x
    if type(x) in (tuple,list) and len(x)<=64:
        for i in x:
            if type(i) not in (int,str):raise Unsupported('Only flat sequences')
            bound(i)
        return x
    raise Unsupported('Value outside bounds')

def expression(source):
    if type(source)!=str or not 1<=len(source)<=512 or not source.isprintable():
        raise Unsupported('Single expression of at most 512 printable characters required')
    try:
        tree=ast.parse(source.strip(),mode='eval').body
        if sum(1 for _ in ast.walk(tree))>128:raise Unsupported('Expression too large')
        printing=isinstance(tree,ast.Call) and isinstance(tree.func,ast.Name) and tree.func.id=='print'
        if printing:
            if tree.keywords or len(tree.args)!=1:raise Unsupported('Only print(value)')
            tree=tree.args[0]
        result=visit(tree)
        text=str(result)
        if not text.isprintable() or len(text)>512:raise Unsupported('Answer too long')
        return text
    except (SyntaxError,TypeError,IndexError,ValueError,ZeroDivisionError,OverflowError,RecursionError) as e:
        raise Unsupported('Допускаются только короткие выражения из разрешённого набора.') from e

BINARY={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Mod:operator.mod,ast.FloorDiv:operator.floordiv}
FUNCTIONS={'min':min,'max':max,'sum':sum,'sorted':sorted,'len':len,'abs':abs}
def integer(node):
    x=visit(node)
    if type(x)!=int:raise Unsupported('Integer required')
    return x

def visit(node):
    if isinstance(node,ast.Constant):return bound(node.value)
    if isinstance(node,(ast.Tuple,ast.List)):
        parts=[visit(i) for i in node.elts]
        return bound(tuple(parts) if isinstance(node,ast.Tuple) else parts)
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
        return bound(integer(node.operand)*(-1 if isinstance(node.op,ast.USub) else 1))
    if isinstance(node,ast.BinOp) and type(node.op) in BINARY:
        return bound(BINARY[type(node.op)](integer(node.left),integer(node.right)))
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
        name=node.func.id
        if name=='range' and 1<=len(node.args)<=3:
            return range(*(integer(n) for n in node.args))
        if name in FUNCTIONS and node.args:
            args=[visit(i) for i in node.args]
            if any(type(x)==range and len(x)>64 for x in args) and name!='len':
                raise Unsupported('Range too long')
            if name in ('min','max') and len(args)==1 and type(args[0])==range and not len(args[0]):
                raise Unsupported('Empty sequence')
            return bound(FUNCTIONS[name](*args))
    if isinstance(node,ast.Subscript):
        obj=visit(node.value)
        if isinstance(node.slice,ast.Slice):
            index=slice(*(None if x is None else integer(x) for x in (node.slice.lower,node.slice.upper,node.slice.step)))
        else:index=integer(node.slice)
        return bound(obj[index])
    raise Unsupported('Unsupported expression')
