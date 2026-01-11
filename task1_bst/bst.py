from dataclasses import dataclass
from typing import Optional, List

@dataclass
class Node:
    key: int
    left: Optional["Node"] = None
    right: Optional["Node"] = None


class BinarySearchTree:
    def __init__(self):
        self.root: Optional[Node] = None

    # ---------- Search ----------
    def search(self, key: int) -> Optional[Node]:
        cur = self.root
        while cur:
            if key == cur.key:
                return cur
            cur = cur.left if key < cur.key else cur.right
        return None

    # ---------- Insert ----------
    def insert(self, key: int) -> None:
        if self.root is None:
            self.root = Node(key)
            return

        cur = self.root
        while True:
            if key < cur.key:
                if cur.left is None:
                    cur.left = Node(key)
                    return
                cur = cur.left
            elif key > cur.key:
                if cur.right is None:
                    cur.right = Node(key)
                    return
                cur = cur.right
            else:
                # ignore duplicates
                return

    # ---------- Delete ----------
    def delete(self, key: int) -> None:
        self.root = self._delete_rec(self.root, key)

    def _delete_rec(self, node: Optional[Node], key: int) -> Optional[Node]:
        if node is None:
            return None

        if key < node.key:
            node.left = self._delete_rec(node.left, key)
        elif key > node.key:
            node.right = self._delete_rec(node.right, key)
        else:
            # Case 1: no child / 1 child
            if node.left is None:
                return node.right
            if node.right is None:
                return node.left

            # Case 2: two children (replace with inorder successor)
            succ = self._min_node(node.right)
            node.key = succ.key
            node.right = self._delete_rec(node.right, succ.key)

        return node

    def _min_node(self, n: Node) -> Node:
        while n.left:
            n = n.left
        return n

    # ---------- Traversals ----------
    def inorder(self) -> List[int]:
        out: List[int] = []
        def dfs(n: Optional[Node]):
            if not n: return
            dfs(n.left)
            out.append(n.key)
            dfs(n.right)
        dfs(self.root)
        return out

    def preorder(self) -> List[int]:
        out: List[int] = []
        def dfs(n: Optional[Node]):
            if not n: return
            out.append(n.key)
            dfs(n.left)
            dfs(n.right)
        dfs(self.root)
        return out

    def postorder(self) -> List[int]:
        out: List[int] = []
        def dfs(n: Optional[Node]):
            if not n: return
            dfs(n.left)
            dfs(n.right)
            out.append(n.key)
        dfs(self.root)
        return out

    def levelorder(self) -> List[int]:
        if not self.root:
            return []
        q = [self.root]
        out: List[int] = []
        while q:
            n = q.pop(0)
            out.append(n.key)
            if n.left: q.append(n.left)
            if n.right: q.append(n.right)
        return out


def ascii_tree(root: Optional[Node]) -> str:
    """
    Sideways ASCII tree plot:
      - right subtree is printed above
      - left subtree below
    """
    lines: List[str] = []

    def rec(n: Optional[Node], prefix: str = "", is_left: bool = True):
        if n is None:
            return
        rec(n.right, prefix + ("│   " if is_left else "    "), False)
        lines.append(prefix + ("└── " if is_left else "┌── ") + str(n.key))
        rec(n.left, prefix + ("    " if is_left else "│   "), True)

    rec(root)
    return "\n".join(lines) if lines else "(empty)"

