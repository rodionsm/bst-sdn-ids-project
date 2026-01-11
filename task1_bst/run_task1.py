from bst import BinarySearchTree, ascii_tree

a = [49, 38, 65, 97, 60, 76, 13, 27, 5, 1]
b = [149, 38, 65, 197, 60, 176, 13, 217, 5, 11]
c = [49, 38, 65, 97, 64, 76, 13, 77, 5, 1, 55, 50, 24]

def build_and_show(lst, name):
    bst = BinarySearchTree()
    print(f"\n=== Build BST from {name} ===")
    for i, x in enumerate(lst, 1):
        bst.insert(x)
        print(f"\nStep {i}: insert {x}")
        print(ascii_tree(bst.root))

    print("\nTraversals:")
    print("inorder   :", bst.inorder())
    print("preorder  :", bst.preorder())
    print("postorder :", bst.postorder())
    print("levelorder:", bst.levelorder())
    return bst

bst_a = build_and_show(a, "a")
bst_b = build_and_show(b, "b")
bst_c = build_and_show(c, "c")

print("\n=== Operations on BST (built from c) ===")
for key in [64, 100]:
    node = bst_c.search(key)
    print(f"search({key}) ->", None if node is None else node.key)

print("\nDelete examples on tree c:")
# leaf (1), one-child node (76 has child 77), two-children node (38)
for key in [1, 76, 38]:
    print(f"\nBefore delete({key}):")
    print(ascii_tree(bst_c.root))
    bst_c.delete(key)
    print(f"After delete({key}):")
    print(ascii_tree(bst_c.root))
    print("inorder:", bst_c.inorder())

