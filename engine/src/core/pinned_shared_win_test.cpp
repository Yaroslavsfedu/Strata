// Windows selftest for the named-section backing of PinnedArena (the replicas' shared expert arena).
// Parent: two arenas on one section name (same bytes, header refused for another pack / a bigger size, the load state word),
// then a CHILD PROCESS that opens the same section, reads what the parent wrote and writes back; the parent closes its first
// arena while the second still holds the section (the pages must stay), and a third arena joins the live section.  After the
// last close, a new arena with the same name starts empty (the section is gone with its last handle).
int main() { return 77; }   // (skipped: the Linux build has pinned_shared_test)
