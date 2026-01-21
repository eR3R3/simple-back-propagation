# simple class tracks the gradients of current operation
class Value:
    def __init__(self, data: float, children = None, operation = ""):
        self.data = data
        self.children: list[Value] = [] if children is None else children
        self.operation = operation
        self.curr_derivative = None
        self.backward = None

    def add_children(self, children):
        for child in children:
            self.add_child(child)

    def add_child(self, child):
        if type(child) == Value:
            self.children.append(child)
        elif type(child) == float:
            self.children.append(child)
        else:
            raise ValueError

    def __add__(self, other):
        out = Value(self.data + other.data, [self, other], "+")
        def backward():
            for child in out.children:
                child.curr_derivative += 1.0 * out.curr_derivative

        out.backward = backward
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, [self, other], "*")
        def backward():
            out.children[0].curr_derivative = out.children[1].data * out.curr_derivative
            out.children[1].curr_derivative = out.children[0].data * out.curr_derivative

        out.backward = backward
        return out

    def relu(self):
        val = 0 if self.data < 0 else self.data
        out = Value(val, [self], "relu")
        def backward():
            if out.data > 0:
                self.curr_derivative = out.curr_derivative
            else:
                self.curr_derivative = 0

        out.backward = backward
        return out


# test code
x1 = Value(3.00)
x2 = Value(4.00)
x3 = Value(5.00)
y1 = x3 * (x1 + x2)
y2 = y1.relu()

y2.curr_derivative = 1
print(y1.curr_derivative)
y2.backward()
print(y1.curr_derivative)
print(x3.curr_derivative)
y1.backward()
print(x3.curr_derivative)




