//! Linear resource leases.
//!
//! A [`ResourceManager`] owns a fixed number of units (memory pages, GPU
//! slots, ...). [`LinearResource`] leases are move-only: they cannot be
//! copied, they are split and merged by consuming the original, and their
//! units go back to the manager when dropped. Rust's ownership rules make
//! this affine rather than strictly linear (a lease may be dropped early),
//! but double use and leaks are ruled out at compile time.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

/// Errors produced when acquiring resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ResourceError {
    /// A lease of zero units was requested.
    #[error("cannot lease zero units")]
    Empty,
    /// Not enough units are free.
    #[error("requested {requested} units, {available} available")]
    Insufficient {
        /// Units requested.
        requested: u64,
        /// Units free at the time of the request.
        available: u64,
    },
}

/// Hands out leases against a fixed capacity.
#[derive(Debug, Clone)]
pub struct ResourceManager {
    capacity: u64,
    available: Arc<AtomicU64>,
}

impl ResourceManager {
    /// A manager with `capacity` free units.
    #[must_use]
    pub fn new(capacity: u64) -> Self {
        Self {
            capacity,
            available: Arc::new(AtomicU64::new(capacity)),
        }
    }

    /// Total units managed.
    #[must_use]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Units not currently leased.
    #[must_use]
    pub fn available(&self) -> u64 {
        self.available.load(Ordering::Acquire)
    }

    /// Leases `units` units.
    ///
    /// # Errors
    ///
    /// Returns [`ResourceError::Empty`] for a zero request and
    /// [`ResourceError::Insufficient`] when too few units are free.
    pub fn acquire(&self, units: u64) -> Result<LinearResource, ResourceError> {
        if units == 0 {
            return Err(ResourceError::Empty);
        }
        self.available
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |a| {
                a.checked_sub(units)
            })
            .map_err(|available| ResourceError::Insufficient {
                requested: units,
                available,
            })?;
        Ok(LinearResource {
            units,
            pool: Arc::clone(&self.available),
        })
    }
}

/// A move-only lease of units from a [`ResourceManager`].
#[must_use = "dropping a lease immediately returns its units"]
pub struct LinearResource {
    units: u64,
    pool: Arc<AtomicU64>,
}

impl fmt::Debug for LinearResource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LinearResource")
            .field("units", &self.units)
            .finish_non_exhaustive()
    }
}

impl LinearResource {
    /// Units held by this lease.
    #[must_use]
    pub fn units(&self) -> u64 {
        self.units
    }

    /// Splits off `units` into a new lease, consuming `self`.
    ///
    /// # Errors
    ///
    /// Returns the original lease unchanged unless `0 < units < self.units()`.
    pub fn split(mut self, units: u64) -> Result<(Self, Self), Self> {
        if units == 0 || units >= self.units {
            return Err(self);
        }
        let rest = Self {
            units: self.units - units,
            pool: Arc::clone(&self.pool),
        };
        self.units = units;
        Ok((self, rest))
    }

    /// Merges two leases from the same manager, consuming both.
    ///
    /// # Errors
    ///
    /// Returns both leases unchanged when they come from different managers.
    pub fn merge(mut self, mut other: Self) -> Result<Self, (Self, Self)> {
        if !Arc::ptr_eq(&self.pool, &other.pool) {
            return Err((self, other));
        }
        self.units += other.units;
        other.units = 0;
        Ok(self)
    }
}

impl Drop for LinearResource {
    fn drop(&mut self) {
        if self.units > 0 {
            self.pool.fetch_add(self.units, Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquire_and_release() {
        let mgr = ResourceManager::new(10);
        let lease = mgr.acquire(7).unwrap();
        assert_eq!(mgr.available(), 3);
        assert_eq!(
            mgr.acquire(4).unwrap_err(),
            ResourceError::Insufficient {
                requested: 4,
                available: 3
            }
        );
        drop(lease);
        assert_eq!(mgr.available(), 10);
        assert_eq!(mgr.acquire(0).unwrap_err(), ResourceError::Empty);
    }

    #[test]
    fn split_and_merge_conserve_units() {
        let mgr = ResourceManager::new(10);
        let lease = mgr.acquire(6).unwrap();
        let (a, b) = lease.split(2).unwrap();
        assert_eq!((a.units(), b.units()), (2, 4));
        let lease = a.merge(b).unwrap();
        assert_eq!(lease.units(), 6);
        let lease = lease.split(6).unwrap_err();
        drop(lease);
        assert_eq!(mgr.available(), 10);
    }

    #[test]
    fn merge_rejects_foreign_lease() {
        let (m1, m2) = (ResourceManager::new(1), ResourceManager::new(1));
        let (a, b) = m1
            .acquire(1)
            .unwrap()
            .merge(m2.acquire(1).unwrap())
            .unwrap_err();
        drop((a, b));
        assert_eq!((m1.available(), m2.available()), (1, 1));
        assert_eq!(m1.capacity(), 1);
    }
}
