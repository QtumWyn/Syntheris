use crate::contracts::{Capability, GluonId};
use crate::gluon::Gluon;

const GLUON_COUNT: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GluonDescriptor {
    pub id: GluonId,
    pub capabilities: &'static [Capability],
}

impl GluonDescriptor {
    pub fn supports(&self, capability: Capability) -> bool {
        self.capabilities.contains(&capability)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistryError {
    DuplicateGluon(GluonId),

    EmptyCapabilities(GluonId),

    DuplicateCapability {
        gluon: GluonId,
        capability: Capability,
    },
}

#[derive(Debug)]
pub struct CapabilityRegistry {
    entries: [Option<GluonDescriptor>; GLUON_COUNT],
}

impl CapabilityRegistry {
    pub const fn new() -> Self {
        Self {
            entries: [None; GLUON_COUNT],
        }
    }

    const fn slot(id: GluonId) -> usize {
        // Map each GluonId to its canonical array index.
        match id {
            GluonId::Trigger => 0,
            GluonId::Impulse => 1,
            GluonId::Lattice => 2,
            GluonId::Resonance => 3,
            GluonId::Equilibrium => 4,
            GluonId::Annealing => 5,
        }
    }

    pub fn register<G: Gluon + ?Sized>(&mut self, gluon: &G) -> Result<(), RegistryError> {
        let id = gluon.id();
        let capabilities = gluon.capabilities();
        let index = Self::slot(id);

        // Reject an already registered Gluon.
        if self.entries[index].is_some() {
            return Err(RegistryError::DuplicateGluon(id));
        }

        // Reject an empty capability slice.
        if capabilities.is_empty() {
            return Err(RegistryError::EmptyCapabilities(id));
        }

        // Reject duplicate capabilities withinthe supplied capability slice.
        for (i, &capability) in capabilities.iter().enumerate() {
            if capabilities[..i].contains(&capability) {
                return Err(RegistryError::DuplicateCapability {
                    gluon: id,
                    capability,
                });
            }
        }

        // Construct a GluonDescriptor and insert it into the corresponding registry slot.
        self.entries[index] = Some(GluonDescriptor { id, capabilities });
        Ok(())
    }

    pub fn get(&self, id: GluonId) -> Option<&GluonDescriptor> {
        // Return a borrowed descriptor from the corresponding registry slot.
        self.entries[Self::slot(id)].as_ref()
    }

    pub fn len(&self) -> usize {
        // Count occupied registry slots.
        self.entries.iter().flatten().count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn providers(&self, capability: Capability) -> impl Iterator<Item = GluonId> + '_ {
        // Iterate over all occupied slots.
        // Filter by capability. Return the corresponding Gluon IDs.
        self.entries
            .iter()
            .flatten()
            .filter(move |descriptor| descriptor.supports(capability))
            .map(|descriptor| descriptor.id)
    }
}

impl Default for CapabilityRegistry {
    fn default() -> Self {
        Self::new()
    }
}
