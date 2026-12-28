import sys, lief
lief.logging.disable()
for p in sys.argv[1:]:
    b = lief.ELF.parse(p)
    b.add(lief.ELF.DynamicEntryRunPath("$ORIGIN"))
    b.write(p)
